"""Cohere Transcribe 2.0 Nano as the recognizer, through transcribe.cpp (GGUF/ggml).

Segment-based like Whistle (the model has no streaming mode): buffer speech, close
the segment after a short silence, transcribe the buffer in one pass on the GPU
(Vulkan), emit one final segment. Measured ~0.1-0.3 s per short clip here, with the
best transcript accuracy of the segment models tested (all stop-phrase cases exact).

The loaded model is shared between calls (via the parakeet module's cache); each call
gets its own session. Echo/hallucination guards are shared with the other recognizers.
"""
from __future__ import annotations

import asyncio
import os
import threading

import numpy as np

from jev_interaction.adapters.base import Segment

from .echo import in_spoken_window, is_echo, is_generic_suspect
from .parakeet import _clean_music, _load

SAMPLE_RATE = 16000
_MODEL_PATH = "models/cohere-nano/cohere-transcribe-2.0-nano-Q8_0.gguf"


def warm() -> None:
    """Load the model and compile graphs in the background at server start."""
    def run() -> None:
        try:
            _, model = _load(_MODEL_PATH, "Vulkan0")
            session = model.session()
            try:
                session.run(np.zeros(SAMPLE_RATE, dtype=np.float32), language="en")
            finally:
                session.close()
        except Exception:                     # noqa: BLE001 - warmup is best-effort
            pass

    threading.Thread(target=run, daemon=True, name="cohere-warm").start()


class CohereRecognizer:
    def __init__(self, language: str = "en", silence_ms: int = 500, rms_threshold: float = 0.006,
                 style: str | None = None):
        self.language = language or "en"
        self.silence_limit = int(os.getenv("COHERE_SILENCE_MS", silence_ms))
        self.rms_threshold = float(os.getenv("COHERE_RMS_THRESHOLD", rms_threshold))
        self.style = style or os.getenv("COHERE_STYLE", "verbatim")
        self.model_path = os.getenv("COHERE_MODEL", _MODEL_PATH)
        self._in: asyncio.Queue = asyncio.Queue()
        self._out: asyncio.Queue[Segment | None] = asyncio.Queue()
        self._worker: asyncio.Task | None = None
        self._session = None

    def _transcribe(self, pcm: np.ndarray) -> str:
        out = self._session.run(pcm, language=self.language, transcript_style=self.style)
        return _clean_music((out.text or "").strip())

    async def connect(self) -> None:
        _, model = await asyncio.to_thread(_load, self.model_path, "Vulkan0")
        self._session = await asyncio.to_thread(model.session)
        self._worker = asyncio.create_task(self._run())

    async def send(self, pcm: bytes) -> None:
        """Queue one frame and return at once: ASR speed must never stall the socket."""
        if not pcm:
            return
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        if not audio.size:
            return
        rms = float(np.sqrt(np.mean(audio * audio)))
        ms = int(audio.size * 1000 / SAMPLE_RATE)
        self._in.put_nowait((audio, rms, ms))

    async def _flush(self, buf: list[np.ndarray]) -> None:
        if not buf:
            return
        pcm = np.concatenate(buf)
        try:
            text = await asyncio.to_thread(self._transcribe, pcm)
        except Exception:                     # noqa: BLE001 - a failed clip must not kill the call
            return
        if text and not is_echo(text, final=True) and not is_generic_suspect(text):
            await self._out.put(Segment(text, final=True))

    async def _run(self) -> None:
        buf: list[np.ndarray] = []
        silence_ms = 0
        heard_ms = 0
        while True:
            item = await self._in.get()
            if item is None:
                if heard_ms > 0:
                    await self._flush(buf)
                return
            audio, rms, ms = item
            buf.append(audio)
            if rms >= self.rms_threshold:
                silence_ms = 0
                heard_ms += ms
            else:
                silence_ms += ms
            close_limit = max(self.silence_limit, 900) if in_spoken_window() else self.silence_limit
            if silence_ms >= close_limit and heard_ms > 0:
                await self._flush(buf)
                buf, silence_ms, heard_ms = [], 0, 0
            elif silence_ms >= 1500:
                if heard_ms > 0:
                    await self._flush(buf)
                buf, silence_ms, heard_ms = [], 0, 0
            elif heard_ms > 120000:           # very long monologue: flush in chunks
                await self._flush(buf)
                buf, silence_ms, heard_ms = [], 0, 0

    async def segments(self):
        while (seg := await self._out.get()) is not None:
            yield seg

    async def close(self) -> None:
        if self._worker is not None:
            await self._in.put(None)
            try:
                await asyncio.wait_for(self._worker, 5)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                self._worker.cancel()
            self._worker = None
        if self._session is not None:
            self._session.close()
            self._session = None
        await self._out.put(None)


def make_cohere(language="en", **_) -> CohereRecognizer:
    return CohereRecognizer(language=language)
