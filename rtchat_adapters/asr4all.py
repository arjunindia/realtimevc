"""asr4all-l as the recognizer: 97M streaming CTC model + VAD, English, CPU.

Jev-Interaction feeds 16 kHz PCM16 frames and reads closed segments. The model's
streaming session (commit_chunk, right_ctx) commits text as it goes; we close a
segment after ~0.35 s of quiet, exactly as the recognizer protocol asks.

The loaded model is shared between calls; each call gets its own streaming session.
"""
from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path

import numpy as np
import torch

from jev_interaction.adapters.base import Segment

_MODEL = None
_LOAD_LOCK = asyncio.Lock()
SAMPLE_RATE = 16000


def _load(model_dir: Path, threads: int):
    global _MODEL
    if _MODEL is None:
        torch.set_num_threads(threads)
        from transformers import AutoModel
        _MODEL = AutoModel.from_pretrained(str(model_dir), trust_remote_code=True).eval()
    return _MODEL


class Asr4allRecognizer:
    def __init__(self, language: str = "en", model: str | None = None, commit_chunk: int | str = 16,
                 right_ctx: int | str = 4, silence_ms: int = 350, preview_every_s: float = 0.5,
                 rms_threshold: float = 0.012, threads: int = 4):
        self.language = language
        self.model_dir = Path(model or os.getenv("ASR4ALL_MODEL", "models/asr4all-l"))
        self.commit_chunk = int(commit_chunk)
        self.right_ctx = int(right_ctx)
        self.silence_limit = silence_ms
        self.preview_every = preview_every_s
        self.rms_threshold = rms_threshold
        self.threads = threads
        self._model = None
        self._session = None
        self._queue: asyncio.Queue[Segment | None] = asyncio.Queue()
        self._lock = asyncio.Lock()
        self._silence_ms = 0
        self._pending = ""
        self._last_partial = ""
        self._last_preview = 0.0

    async def connect(self) -> None:
        async with _LOAD_LOCK:
            self._model = await asyncio.to_thread(_load, self.model_dir, self.threads)
        self._session = await asyncio.to_thread(self._model.session, commit_chunk=self.commit_chunk,
                                                right_ctx=self.right_ctx)

    def _new_session(self):
        return self._model.session(commit_chunk=self.commit_chunk, right_ctx=self.right_ctx)

    async def send(self, pcm: bytes) -> None:
        if not pcm:
            return
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        if not audio.size:
            return
        rms = float(np.sqrt(np.mean(audio * audio)))
        ms = int(audio.size * 1000 / SAMPLE_RATE)
        async with self._lock:
            if self._session is None:
                return
            committed = await asyncio.to_thread(self._session.accept, torch.from_numpy(audio))
            if committed:
                self._pending = committed
            self._silence_ms = 0 if rms >= self.rms_threshold else self._silence_ms + ms

            if self._silence_ms == 0 and self._pending:
                now = time.monotonic()
                if now - self._last_preview >= self.preview_every:
                    self._last_preview = now
                    tail = await asyncio.to_thread(self._session.preview)
                    if tail and tail != self._last_partial:
                        self._last_partial = tail
                        await self._queue.put(Segment(tail, final=False))
            elif self._silence_ms >= self.silence_limit and self._pending:
                final = await asyncio.to_thread(self._session.finish)
                if final.strip():
                    await self._queue.put(Segment(final.strip(), final=True))
                self._session = await asyncio.to_thread(self._new_session)
                self._silence_ms, self._pending, self._last_partial = 0, "", ""
            elif self._silence_ms >= 1000:
                # nothing to flush: drop the silent buffer so a long quiet call does not grow it
                self._session = await asyncio.to_thread(self._new_session)
                self._silence_ms = 0

    async def segments(self):
        while (seg := await self._queue.get()) is not None:
            yield seg

    async def close(self) -> None:
        async with self._lock:
            if self._session is not None and self._pending:
                final = await asyncio.to_thread(self._session.finish)
                if final.strip():
                    await self._queue.put(Segment(final.strip(), final=True))
            self._session = None
            await self._queue.put(None)


def make_asr(language="en", **_) -> Asr4allRecognizer:
    return Asr4allRecognizer(language=language)
