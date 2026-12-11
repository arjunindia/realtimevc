"""nano-edge-tts as the synthesizer: 3.3M-parameter Kokoro distillation, 24 kHz, CPU.

Each spoken line is rendered whole (a few milliseconds per second of audio) and
yielded as a WAV stream in chunks, so the page's player can start on the first one.
"""
from __future__ import annotations

import asyncio
import os
import struct
import sys
import threading
from pathlib import Path

import numpy as np

_TTS = None
_LOAD_LOCK = threading.Lock()
SAMPLE_RATE = 24000
CHUNK_BYTES = 16384


def _wav_header(sample_rate: int, data_bytes: int, channels: int = 1, width: int = 2) -> bytes:
    return (b"RIFF" + struct.pack("<I", 36 + data_bytes) + b"WAVEfmt "
            + struct.pack("<IHHIIHH", 16, 1, channels, sample_rate,
                          sample_rate * channels * width, channels * width, width * 8)
            + b"data" + struct.pack("<I", data_bytes))


def _load(model_dir: Path):
    global _TTS
    with _LOAD_LOCK:
        if _TTS is None:
            if str(model_dir) not in sys.path:
                sys.path.insert(0, str(model_dir))
            from nano_tts import load
            _TTS = load(folder=str(model_dir), device="cpu")
    return _TTS


class NanoTtsSynth:
    media_type = "audio/wav"

    def __init__(self, voice: str | None = None, model_dir: str | None = None):
        self.voice = voice or os.getenv("NANO_TTS_VOICE", "af_heart")
        self.model_dir = Path(model_dir or os.getenv("NANO_TTS_MODEL", "models/nano-edge-tts"))

    def _render(self, text: str) -> bytes:
        tts = _load(self.model_dir)
        if self.voice not in tts._voices:
            # Custom voicepack (Kokoro .pt style tensor): drop a file named
            # <voice>.pt in models/nano-edge-tts/voices/ or voice-blends/ and set
            # NANO_TTS_VOICE to its name (must start with a/b for the accent).
            for cand in (self.model_dir / "voices" / f"{self.voice}.pt",
                         Path("voice-blends") / f"{self.voice}.pt",
                         self.model_dir / f"{self.voice}.pt"):
                if cand.is_file():
                    import torch
                    tts._voices[self.voice] = torch.load(cand, weights_only=True, map_location="cpu")
                    break
        audio = np.asarray(tts(text, voice=self.voice, speed=float(os.getenv("NANO_TTS_SPEED", "1.0"))), dtype=np.float32)
        pitch = float(os.getenv("NANO_PITCH_UP", "1.0"))
        if pitch != 1.0 and audio.size:
            if os.getenv("NANO_PITCH_MODE", "resample") == "psola":
                try:
                    from .psola import shift_pitch
                    audio = shift_pitch(audio, pitch, SAMPLE_RATE)
                except Exception:             # noqa: BLE001 - fall back to resample
                    n = int(len(audio) / pitch)
                    audio = np.interp(np.arange(n) * pitch, np.arange(len(audio)), audio).astype(np.float32)
            else:
                # Resample-up: pitch and tempo both scale by `pitch`. Compensate tempo
                # with NANO_TTS_SPEED<1 (e.g. pitch 1.18 + speed 0.9) for a pure raise.
                n = int(len(audio) / pitch)
                audio = np.interp(np.arange(n) * pitch, np.arange(len(audio)), audio).astype(np.float32)
        from .echo import register_spoken
        register_spoken(text, len(audio) / SAMPLE_RATE)
        pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
        return _wav_header(SAMPLE_RATE, pcm.nbytes) + pcm.tobytes()

    async def audio(self, text: str):
        wav = await asyncio.to_thread(self._render, text)
        for i in range(0, len(wav), CHUNK_BYTES):
            yield wav[i:i + CHUNK_BYTES]


def make_tts(voice=None, **_) -> NanoTtsSynth:
    return NanoTtsSynth(voice=voice)
