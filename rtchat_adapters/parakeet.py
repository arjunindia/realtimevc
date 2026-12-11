"""GPU Parakeet-family recognizer through transcribe.cpp (GGUF/ggml): English, with punctuation.

Two streaming modes, by model file name:

- `nemotron...` models: cache-aware streaming. Encoder state is carried between
  chunks, so a chunk costs only its own audio. `att_context_right` picks lookahead
  (6 = 480 ms). This is the realtime path.
- other (parakeet-unified): buffered streaming. Every chunk re-encodes a sliding
  [left | chunk | right] window (5.6 s left by default), which is ~5-30x the compute
  and can fall behind realtime on this GPU. Kept as an alternative.

The model runs on the GPU through Vulkan (transcribe.cpp 0.6.0's CUDA streaming path
returns blanks for parakeet-unified; Vulkan is correct for both).

Feeding is decoupled from the caller: `send()` only queues the frame, a worker task
does the streaming. The session awaits `send()` on its WebSocket loop, so a slow
feed used to stall the socket itself (frames piling up behind it, connection drops).
Now the socket never waits on ASR.

The loaded model is shared between calls; each call gets its own session and stream.
"""
from __future__ import annotations

import asyncio
import os
import re
import time
from pathlib import Path

import numpy as np

from jev_interaction.adapters.base import Segment

from .echo import in_spoken_window, is_echo, is_generic_suspect

_MODELS: dict[tuple[str, str], object] = {}
_LOAD_LOCK = asyncio.Lock()
SAMPLE_RATE = 16000
_MUSIC_RE = re.compile(r"[♪♫♬#]+")


def _clean_music(text: str) -> str:
    """Moonshine emits ♪♪♪ for bleed/unknown sounds; it only pollutes the transcript."""
    return " ".join(_MUSIC_RE.sub(" ", text).split())


def _load(model_path: Path, device_name: str):
    key = (str(model_path), device_name)
    if key not in _MODELS:
        import transcribe_cpp as tc
        tc.set_log_callback(None)          # the native scheduler logs every buffer at info level
        device = next((d for d in tc.backends() if d.name == device_name), None)
        _MODELS[key] = (tc, tc.Model(str(model_path), backend="vulkan" if device else "auto", device=device))
    return _MODELS[key]


def warm(model_path: Path, device_name: str) -> None:
    """Load in the background at server start, and compile the streaming graphs with a
    silence stream, so the first call does not pay the first-chunk cost mid-conversation."""
    def run() -> None:
        tc, model = _load(model_path, device_name)
        session = model.session()
        try:
            name = model_path.name.lower()
            if "moonshine" in name:
                stream = session.stream(family=tc.MoonshineStreamingOptions())
            elif "nemotron" in name:
                stream = session.stream(family=tc.ParakeetStreamOptions(att_context_right=6))
            else:
                stream = session.stream()
            stream.feed(np.zeros(32000, dtype=np.float32))
            stream.finalize()
            stream.reset()
        finally:
            session.close()

    import threading
    threading.Thread(target=run, daemon=True, name="parakeet-warm").start()


class ParakeetRecognizer:
    def __init__(self, language: str = "en", model: str | None = None, left_ms: int | str = 5600,
                 chunk_ms: int | str = 160, right_ms: int | str = 160, att_right: int | str = 6,
                 cache_aware: bool | None = None, silence_ms: int = 350,
                 preview_every_s: float = 0.3, rms_threshold: float = 0.006,
                 device_name: str = "Vulkan0", threads: int = 0):
        self.language = language
        self.model_path = Path(model or os.getenv("PARAKEET_MODEL", "models/nemotron-streaming/nemotron-speech-streaming-en-0.6b-Q8_0.gguf"))
        self.buf = {"left_ms": int(left_ms), "chunk_ms": int(chunk_ms), "right_ms": int(right_ms)}
        self.att_right = int(os.getenv("PARAKEET_ATT_RIGHT", att_right))
        name = self.model_path.name.lower()
        self.moonshine = "moonshine" in name
        self.cache_aware = ("nemotron" in name) if cache_aware is None else cache_aware
        self.silence_limit = int(os.getenv("PARAKEET_SILENCE_MS", silence_ms))
        self.preview_every = preview_every_s
        self.rms_threshold = float(os.getenv("PARAKEET_RMS_THRESHOLD", rms_threshold))
        self.device_name = device_name
        self.threads = threads
        self._tc = None
        self._model = None
        self._session = None
        self._stream = None
        self._in: asyncio.Queue = asyncio.Queue()
        self._out: asyncio.Queue[Segment | None] = asyncio.Queue()
        self._worker: asyncio.Task | None = None
        self._silence_ms = 0
        self._heard_ms = 0
        self._stream_ms = 0
        self._last_partial = ""
        self._last_preview = 0.0

    def _close_limit(self) -> int:
        # During playback, wait longer before closing a segment: the pauses between
        # the agent's sentences would otherwise finalize the stream into hallucinated
        # filler ("Thank you.") from the echo residue. Floor decisions use partials,
        # so a later final during playback costs nothing.
        return max(self.silence_limit, 900) if in_spoken_window() else self.silence_limit

    def _open_stream(self):
        if self.moonshine:
            return self._session.stream(family=self._tc.MoonshineStreamingOptions())
        if self.cache_aware:
            family = self._tc.ParakeetStreamOptions(att_context_right=self.att_right)
            if "3.5" in self.model_path.name:    # nemotron-3.5 is prompt-conditioned: a language tag is required
                return self._session.stream(language="en-US", family=family)
            return self._session.stream(family=family)
        return self._session.stream(family=self._tc.ParakeetBufferedStreamOptions(**self.buf))

    def _reset_stream(self):
        self._stream_ms = 0
        if self._stream is not None:
            try:
                self._stream.reset()
            finally:
                self._stream = self._open_stream()

    async def connect(self) -> None:
        async with _LOAD_LOCK:
            self._tc, self._model = await asyncio.to_thread(_load, self.model_path, self.device_name)
        self._session = await asyncio.to_thread(self._model.session, n_threads=self.threads)
        self._stream = await asyncio.to_thread(self._open_stream)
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
        if os.getenv("RTCAST_DEBUG_ASR"):
            print(f"    arrive q={self._in.qsize()} rms={rms:.3f} t={time.monotonic():.2f}", flush=True)
        self._in.put_nowait((audio, rms, ms))

    async def _run(self) -> None:
        while True:
            item = await self._in.get()
            if item is None:
                return
            audio, rms, ms = item
            if self._stream is None:
                continue
            try:
                _t = time.perf_counter()
                await asyncio.to_thread(self._stream.feed, audio)
                if os.getenv("RTCAST_DEBUG_ASR"):
                    print(f"    feed {(time.perf_counter() - _t) * 1000:.0f}ms q={self._in.qsize()} rms={rms:.3f}", flush=True)
                text = self._stream.text()
            except Exception:                     # noqa: BLE001 - a failed stream must not kill the call
                try:
                    await asyncio.to_thread(self._reset_stream)
                except Exception:                 # noqa: BLE001
                    pass
                continue
            self._silence_ms = 0 if rms >= self.rms_threshold else self._silence_ms + ms
            self._stream_ms += ms
            if rms >= self.rms_threshold:
                self._heard_ms += ms

            if self.moonshine and self._stream_ms >= 75000:
                # moonshine-streaming caps a stream at 81.9 s and ignores later audio:
                # flush and reopen well before that so a long monologue keeps transcribing.
                try:
                    await asyncio.to_thread(self._stream.finalize)
                    aged = _clean_music((self._stream.text().full or "").strip())
                    if aged.endswith(", said"):
                        aged = aged[: -len(", said")].rstrip(" ,")
                except Exception:                 # noqa: BLE001
                    aged = ""
                if aged and not is_echo(aged, final=True) \
                        and not is_generic_suspect(aged):
                    await self._out.put(Segment(aged, final=True))
                self._silence_ms, self._heard_ms, self._last_partial = 0, 0, ""
                try:
                    await asyncio.to_thread(self._reset_stream)
                except Exception:                 # noqa: BLE001
                    pass
            elif self._silence_ms == 0 and text.full:
                now = time.monotonic()
                if now - self._last_preview >= self.preview_every:
                    self._last_preview = now
                    full = _clean_music(text.full)
                    if full and full != self._last_partial and not is_echo(full, final=False) \
                            and not (in_spoken_window() and is_generic_suspect(full)):
                        self._last_partial = full
                        if os.getenv("RTCAST_DEBUG_ASR"):
                            print(f"    partial emit: {full!r}", flush=True)
                        await self._out.put(Segment(full, final=False))
            elif self._silence_ms >= self._close_limit() and (self._heard_ms > 0 or text.full):
                # Finalize even when no chunk has emitted yet: short utterances may not
                # reach a chunk boundary before the pause, and dropping the buffer here
                # (the old >=1000 ms reset) silently ate 2-word turns.
                try:
                    await asyncio.to_thread(self._stream.finalize)
                    final = _clean_music((self._stream.text().full or "").strip())
                    if final.endswith(", said"):       # nemotron finalize artifact at sentence pauses
                        final = final[: -len(", said")].rstrip(" ,")
                except Exception:                 # noqa: BLE001
                    final = ""
                if final and not is_echo(final, final=True) \
                        and not is_generic_suspect(final):
                    if os.getenv("RTCAST_DEBUG_ASR"):
                        print(f"    final emit: {final!r}", flush=True)
                    await self._out.put(Segment(final, final=True))
                self._silence_ms, self._heard_ms, self._last_partial = 0, 0, ""
                try:
                    await asyncio.to_thread(self._reset_stream)
                except Exception:                 # noqa: BLE001
                    pass
            elif self._silence_ms >= 1500:
                # Long quiet: flush whatever the stream holds (quiet speech may never
                # have crossed the RMS bar) instead of discarding it with a reset.
                if text.full:
                    try:
                        await asyncio.to_thread(self._stream.finalize)
                        aged = _clean_music((self._stream.text().full or "").strip())
                        if aged.endswith(", said"):
                            aged = aged[: -len(", said")].rstrip(" ,")
                    except Exception:                 # noqa: BLE001
                        aged = ""
                    if aged and not is_echo(aged, final=True) \
                            and not (in_spoken_window() and is_generic_suspect(aged)):
                        await self._out.put(Segment(aged, final=True))
                self._silence_ms, self._heard_ms, self._last_partial = 0, 0, ""
                try:
                    await asyncio.to_thread(self._reset_stream)
                except Exception:                 # noqa: BLE001
                    pass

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
        if self._stream is not None:
            try:
                await asyncio.to_thread(self._stream.reset)
            except Exception:                     # noqa: BLE001
                pass
            self._stream = None
        if self._session is not None:
            self._session.close()
            self._session = None
        await self._out.put(None)


def make_parakeet(language="en", **_) -> ParakeetRecognizer:
    return ParakeetRecognizer(language=language)
