"""PocketTTS-RAVEN (Kyutai Pocket TTS ONNX bundle) as the synthesizer.

Voice cloning from a short reference clip (6-15 s of clean speech): the voice is
picked per rendered line, so swapping clones is just changing the setting --
no restart. Resolution order for the voice name/path:

1. RAVEN_VOICE env (Settings -> Voice; applies to the very next line)
2. the profile's `voices.raven` entry (factory argument)
3. "erina"

A name without a path is looked up as <name>.wav/.mp3/.flac/.ogg in (in order)
voices/, voice-blends/, tools/pocket-tts-raven/voices/, tools/kvoicewalk/ under
the repo root. Drop clones in voices/ and set RAVEN_VOICE to the file's stem.

Uses the stock Python ONNX driver (tools/pocket-tts-raven/pocket_tts_onnx.py)
on CPU: ~0.35x realtime here, vs nano-tts at ~0.013x -- slower per line, but it
clones an arbitrary reference voice. Models: tools/pocket-tts-raven/onnx/
(downloaded hash-verified bundle; see scripts/test_raven_threads.py history).
"""
from __future__ import annotations

import asyncio
import os
import struct
import sys
import threading
from pathlib import Path

import numpy as np

SAMPLE_RATE = 24000
CHUNK_BYTES = 16384
_REPO = Path(__file__).resolve().parent.parent

_TTS = None
_LOAD_LOCK = threading.Lock()
_GEN_LOCK = threading.Lock()


def _wav_header(sample_rate: int, data_bytes: int, channels: int = 1, width: int = 2) -> bytes:
    return (b"RIFF" + struct.pack("<I", 36 + data_bytes) + b"WAVEfmt "
            + struct.pack("<IHHIIHH", 16, 1, channels, sample_rate,
                          sample_rate * channels * width, channels * width, width * 8)
            + b"data" + struct.pack("<I", data_bytes))


def _home() -> Path:
    return Path(os.getenv("RAVEN_HOME", str(_REPO / "tools" / "pocket-tts-raven")))


def _load():
    global _TTS
    with _LOAD_LOCK:
        if _TTS is None:
            home = _home()
            if str(home) not in sys.path:
                sys.path.insert(0, str(home))
            from pocket_tts_onnx import PocketTTSOnnx

            _TTS = PocketTTSOnnx(
                models_dir=str(home / "onnx"),
                language=os.getenv("RAVEN_LANGUAGE", "english_2026-04"),
                precision=os.getenv("RAVEN_PRECISION", "int8"),
                device="cpu",
                temperature=float(os.getenv("RAVEN_TEMPERATURE", "0.7")),
                lsd_steps=int(os.getenv("RAVEN_LSD_STEPS", "1")),
            )
    return _TTS


def _search_roots() -> list[Path]:
    return [_REPO / "voices", _REPO / "voice-blends", _home() / "voices",
            _REPO / "tools" / "kvoicewalk"]


def resolve_voice(name: str) -> Path:
    """Resolve a voice stem or path to a reference-audio file."""
    p = Path(name)
    if p.is_file():
        return p
    if not p.is_absolute():
        for root in _search_roots():
            for ext in (".wav", ".mp3", ".flac", ".ogg"):
                cand = root / f"{name}{ext}"
                if cand.is_file():
                    return cand
    searched = ", ".join(str(r) for r in _search_roots())
    raise FileNotFoundError(
        f"RAVEN voice {name!r} not found (looked in: {searched}); "
        "drop a .wav/.mp3 clone there or set RAVEN_VOICE to a full path")


class RavenTtsSynth:
    media_type = "audio/wav"

    def __init__(self, voice: str | None = None):
        self.voice = voice  # profile voices.raven, may be None

    def _pick_voice(self) -> Path:
        env = (os.getenv("RAVEN_VOICE") or "").strip()
        return resolve_voice(env or self.voice or "erina")

    def _render(self, text: str) -> bytes:
        tts = _load()
        voice = self._pick_voice()
        with _GEN_LOCK:  # one generation at a time: keeps CPU contention predictable
            audio = np.asarray(tts.generate(text, voice=str(voice)), dtype=np.float32)
        from .echo import register_spoken
        register_spoken(text, len(audio) / SAMPLE_RATE)
        pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
        return _wav_header(SAMPLE_RATE, pcm.nbytes) + pcm.tobytes()

    async def audio(self, text: str):
        wav = await asyncio.to_thread(self._render, text)
        for i in range(0, len(wav), CHUNK_BYTES):
            yield wav[i:i + CHUNK_BYTES]


def make_raven_tts(voice=None, **_) -> RavenTtsSynth:
    return RavenTtsSynth(voice=voice)
