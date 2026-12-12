"""Render the phonon clone at PHONON_PITCH=0.85 for A/B against the unshifted samples."""
import os

os.environ["PHONON_PITCH"] = "0.85"
os.environ.setdefault("PHONON_VOICE", "phonon-clone")

import pathlib  # noqa: E402

import numpy as np  # noqa: E402
import pyworld as pw  # noqa: E402
import soundfile as sf  # noqa: E402

from rtchat_adapters.phonon_tts import make_phonon_tts  # noqa: E402

OUT = pathlib.Path("voice-blends/phonon-test")
synth = make_phonon_tts(voice="phonon-clone")
line = "Hey! I'm Erina. I was just listening to Linkin Park before class."
wav = synth._render(line)
data, sr = sf.read(__import__("io").BytesIO(wav), dtype="float64")
p = OUT / "clone_pitch85.wav"
sf.write(str(p), data, sr)
f0, _ = pw.harvest(data, sr)
v = f0[f0 > 0]
print(f"pitch85: medianF0={np.median(v):.0f}Hz -> {p}")
