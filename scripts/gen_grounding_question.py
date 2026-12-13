"""Synthesize a factual question with the Phonon clone for smoke/grounding tests."""
import os

os.environ.setdefault("PHONON_VOICE", "phonon-clone2")

import soundfile as sf  # noqa: E402

from rtchat_adapters.phonon_tts import make_phonon_tts  # noqa: E402

synth = make_phonon_tts(voice="phonon-clone2")
wav = synth._render("Who won the latest Formula One race today?")
data, sr = sf.read(__import__("io").BytesIO(wav), dtype="float32")
out = r"C:\Users\arjun\AppData\Local\Temp\opencode\question.wav"
sf.write(out, data, sr)
print(f"wrote {out} ({len(data) / sr:.1f}s)")
