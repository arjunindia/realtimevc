"""Phonon adapter test with the user's Studio-cloned voice (voices/phonon-clone.safetensors)."""
import os
import pathlib
import time

import numpy as np
import soundfile as sf

os.environ.setdefault("PHONON_VOICE", "phonon-clone")
from rtchat_adapters.phonon_tts import make_phonon_tts  # noqa: E402

OUT = pathlib.Path("voice-blends/phonon-test")
LINES = [
    "Hey! I'm Erina. I was just listening to Linkin Park before class.",
    "Oh, stop it, you're going to make me blush.",
]


def median_f0(x: np.ndarray) -> float:
    frame, hop = 1024, 512
    vals = []
    for i in range(0, len(x) - frame, hop):
        f = x[i:i + frame] * np.hanning(frame)
        if np.sqrt(np.mean(f ** 2)) < 0.02:
            continue
        c = np.correlate(f, f, mode="full")[frame - 1:]
        lo, hi = int(24000 / 400), int(24000 / 80)
        lag = lo + int(np.argmax(c[lo:hi]))
        if c[lag] > 0.3 * c[0]:
            vals.append(24000 / lag)
    return float(np.median(vals)) if vals else 0.0


def main() -> None:
    synth = make_phonon_tts(voice="phonon-clone")
    for i, line in enumerate(LINES):
        for rep in range(2):
            t0 = time.perf_counter()
            wav = synth._render(line)
            took = time.perf_counter() - t0
            data, sr = sf.read(__import__("io").BytesIO(wav), dtype="float32")
            p = OUT / f"clone_{i}_r{rep}.wav"
            sf.write(str(p), data, sr)
            print(f"clone line{i} r{rep}: wall={took:.2f}s audio={len(data) / sr:.2f}s "
                  f"RTF={took / (len(data) / sr):.3f} F0~{median_f0(data):.0f}Hz -> {p}", flush=True)


if __name__ == "__main__":
    main()
