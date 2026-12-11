"""Render the walked pack with pitch-up combos and measure F0."""
import pathlib
import sys

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, "models/nano-edge-tts")
from nano_tts import load  # noqa: E402

OUT = pathlib.Path("voice-blends/walk-test")
SR = 24000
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
        lo, hi = int(SR / 400), int(SR / 80)
        lag = lo + int(np.argmax(c[lo:hi]))
        if c[lag] > 0.3 * c[0]:
            vals.append(SR / lag)
    return float(np.median(vals)) if vals else 0.0


def up(x: np.ndarray, ratio: float) -> np.ndarray:
    n = int(len(x) / ratio)
    return np.interp(np.arange(n) * ratio, np.arange(len(x)), x).astype(np.float32)


def main() -> None:
    tts = load(folder="models/nano-edge-tts", device="cpu")
    tts._voices["af_erina1"] = torch.load("voice-blends/af_erina1.pt", weights_only=True, map_location="cpu")
    combos = [
        ("walk_plain", 1.0, 1.0),
        ("walk_up115_spd88", 1.15, 0.88),
        ("walk_up115", 1.15, 1.0),
        ("walk_up122_spd85", 1.22, 0.85),
    ]
    for name, pitch, speed in combos:
        f0s = []
        for i, line in enumerate(LINES):
            audio = np.asarray(tts(line, voice="af_erina1", speed=speed), dtype=np.float32)
            if pitch != 1.0:
                audio = up(audio, pitch)
            sf.write(str(OUT / f"{name}_{i}.wav"), audio, SR)
            f0s.append(median_f0(audio))
        print(f"{name:18} pitch={pitch} speed={speed} median F0 ~{np.mean(f0s):.0f} Hz", flush=True)


if __name__ == "__main__":
    main()
