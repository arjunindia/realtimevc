"""Phonon (Gradium xn-ptts) as the synthesizer: Rust runtime via the `ptts`
Python wheel, 24 kHz mono, CPU. No torch.

Voices: the checkpoint default, catalog voices, and custom voices as
.safetensors files (e.g. cloned in Gradium Studio and downloaded). Resolution
order for the voice name:

1. PHONON_VOICE env (Settings -> Voice; applies to the next line)
2. the profile's `voices.phonon` entry (factory argument)
3. "default"

A name matching voices/<name>.safetensors (or voice-blends/) is registered
with add_voice() on first use; other names are passed to synth as-is
(checkpoint/catalog voices). Delivery is whole-line WAV like nano-tts;
the driver's stream() exists but <audio>-element playback of open-ended
WAV regresses (see Raven adapter notes), so lines render whole here.
"""
from __future__ import annotations

import asyncio
import os
import struct
import threading
from pathlib import Path

import numpy as np

SAMPLE_RATE = 24000
CHUNK_BYTES = 16384
_REPO = Path(__file__).resolve().parent.parent

_TTS = None
_LOAD_LOCK = threading.Lock()
_GEN_LOCK = threading.Lock()
_REGISTERED: set[str] = set()


def _wav_header(sample_rate: int, data_bytes: int, channels: int = 1, width: int = 2) -> bytes:
    return (b"RIFF" + struct.pack("<I", 36 + data_bytes) + b"WAVEfmt "
            + struct.pack("<IHHIIHH", 16, 1, channels, sample_rate,
                          sample_rate * channels * width, channels * width, width * 8)
            + b"data" + struct.pack("<I", data_bytes))


def _load():
    global _TTS
    with _LOAD_LOCK:
        if _TTS is None:
            import ptts

            quant = os.getenv("PHONON_QUANT", "q8_0")
            try:
                _TTS = ptts.TTS(lang=os.getenv("PHONON_LANG", "en"), quant=quant)
            except TypeError:
                _TTS = ptts.TTS(lang=os.getenv("PHONON_LANG", "en"))
    return _TTS


def _voice_file(name: str) -> Path | None:
    p = Path(name)
    if p.is_file():
        return p
    for root in (_REPO / "voices", _REPO / "voice-blends"):
        cand = root / f"{name}.safetensors"
        if cand.is_file():
            return cand
    return None


class PhononTtsSynth:
    media_type = "audio/wav"

    def __init__(self, voice: str | None = None):
        self.voice = voice  # profile voices.phonon, may be None

    def _pick_voice(self, tts) -> str:
        env = (os.getenv("PHONON_VOICE") or "").strip()
        name = env or self.voice or "default"
        if name != "default" and name not in _REGISTERED:
            f = _voice_file(name)
            if f is not None:
                tts.add_voice(name, str(f))
                _REGISTERED.add(name)
                return name
            if name in list(tts.voices):
                _REGISTERED.add(name)
                return name
            return "default"
        return name

    def _render(self, text: str) -> bytes:
        tts = _load()
        voice = self._pick_voice(tts)
        with _GEN_LOCK:  # ptts requests are serial anyway; keep contention predictable
            try:
                audio = np.asarray(tts.synth(text, voice=voice), dtype=np.float32)
            except TypeError:
                audio = np.asarray(tts.synth(text), dtype=np.float32)
        pitch = float(os.getenv("PHONON_PITCH", "1.0"))
        if pitch != 1.0 and audio.size:
            try:  # optional PSOLA shift (formant-preserving); default off
                from .psola import shift_pitch
                audio = shift_pitch(audio, pitch, SAMPLE_RATE)
            except Exception:  # noqa: BLE001 - cosmetic only; voice still speaks
                pass
        from .echo import register_spoken
        register_spoken(text, len(audio) / SAMPLE_RATE)
        pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
        return _wav_header(SAMPLE_RATE, pcm.nbytes) + pcm.tobytes()

    async def audio(self, text: str):
        wav = await asyncio.to_thread(self._render, text)
        for i in range(0, len(wav), CHUNK_BYTES):
            yield wav[i:i + CHUNK_BYTES]


def make_phonon_tts(voice=None, **_) -> PhononTtsSynth:
    return PhononTtsSynth(voice=voice)
