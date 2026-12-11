"""Whistle (Cactus Compute) as the recognizer: 16.9 MB clip-based ASR, CPU, no streaming.

Whistle transcribes a whole clip in one pass (non-causal encoder), so this adapter is
segment-based like the old openai-compatible recognizer: buffer the user's speech,
close the segment after a short silence, transcribe the buffer (plus keyword bias for
names this persona uses), and emit one final segment. There are no partials, so the
floor decision works from closed segments only; turn-taking still leans on the sound
model. Segment latency is ~200-350 ms of Whistle itself on this CPU.

Echo/hallucination guards are shared with the streaming recognizer: segments matching
the agent's just-spoken lines, or exact generic filler phrases, are dropped.
"""
from __future__ import annotations

import asyncio
import os
import threading

import numpy as np

from jev_interaction.adapters.base import Segment

from .echo import in_spoken_window, is_echo, is_generic_suspect
from .parakeet import _clean_music

SAMPLE_RATE = 16000
_MODEL_LOCK = threading.Lock()


def warm() -> None:
    """Load the model in the background at server start."""
    def run() -> None:
        try:
            import cactus
            cactus.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), language="en")
        except Exception:                     # noqa: BLE001 - warmup is best-effort
            pass

    threading.Thread(target=run, daemon=True, name="whistle-warm").start()


class WhistleRecognizer:
    def __init__(self, language: str = "en", silence_ms: int = 500, rms_threshold: float = 0.006,
                 keywords: str | None = None):
        self.language = language or "en"
        self.silence_limit = int(os.getenv("WHISTLE_SILENCE_MS", silence_ms))
        self.rms_threshold = float(os.getenv("WHISTLE_RMS_THRESHOLD", rms_threshold))
        kw = keywords if keywords is not None else os.getenv("WHISTLE_KEYWORDS", "Erina,Toreba,Linkin Park")
        self.keywords = [k.strip() for k in kw.split(",") if k.strip()] or None
        self._in: asyncio.Queue = asyncio.Queue()
        self._out: asyncio.Queue[Segment | None] = asyncio.Queue()
        self._worker: asyncio.Task | None = None
        self._cactus = None

    def _transcribe(self, pcm: np.ndarray) -> str:
        with _MODEL_LOCK:
            if self._cactus is None:
                import cactus
                self._cactus = cactus
            out = self._cactus.transcribe(pcm, language=self.language, keywords=self.keywords)
        return _clean_music((out or {}).get("text") or "").strip()

    async def connect(self) -> None:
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
            elif silence_ms >= 1500 and heard_ms == 0:
                buf, silence_ms = [], 0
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
        await self._out.put(None)


def make_whistle(language="en", **_) -> WhistleRecognizer:
    return WhistleRecognizer(language=language)
