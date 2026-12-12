"""Render the second Studio clone (voices/phonon-clone2.safetensors) + F0."""
import os
import pathlib
import time

import numpy as np
import pyworld as pw
import soundfile as sf

os.environ["PHONON_VOICE"] = "phonon-clone2"
from rtchat_adapters.phonon_tts import make_phonon_tts  # noqa: E402

OUT = pathlib.Path("voice-blends/phonon-test")
LINES = [
    "Hey! I'm Erina. I was just listening to Linkin Park before class.",
    "Oh, stop it, you're going to make me blush.",
]


def median_f0(x: np.ndarray) -> float:
    f0, _ = pw.harvest(x.astype(np.float64), 24000)
    v = f0[f0 > 0]
    return float(np.median(v)) if len(v) else 0.0


def main() -> None:
    synth = make_phonon_tts(voice="phonon-clone2")
    for i, line in enumerate(LINES):
        for rep in range(2):
            t0 = time.perf_counter()
            wav = synth._render(line)
            took = time.perf_counter() - t0
            data, sr = sf.read(__import__("io").BytesIO(wav), dtype="float32")
            p = OUT / f"clone2_{i}_r{rep}.wav"
            sf.write(str(p), data, sr)
            print(f"clone2 line{i} r{rep}: wall={took:.2f}s audio={len(data) / sr:.2f}s "
                  f"RTF={took / (len(data) / sr):.3f} F0~{median_f0(data):.0f}Hz -> {p}", flush=True)


if __name__ == "__main__":
    main()
