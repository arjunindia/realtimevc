"""Compare pitch-up methods on the walked pack: resample vs pyworld formant-preserving.

Renders the plain nano output once per line, then applies each method; reports F0 + timing.
"""
import pathlib
import sys
import time

import numpy as np
import pyworld as pw
import soundfile as sf
import torch

sys.path.insert(0, "models/nano-edge-tts")
from nano_tts import load  # noqa: E402

OUT = pathlib.Path("voice-blends/pitch2")
OUT.mkdir(parents=True, exist_ok=True)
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


def resample_up(x: np.ndarray, ratio: float) -> np.ndarray:
    n = int(len(x) / ratio)
    return np.interp(np.arange(n) * ratio, np.arange(len(x)), x).astype(np.float32)


def world_shift(x: np.ndarray, ratio: float, formant: float = 1.0) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    f0, t = pw.harvest(x.astype(np.float64), SR)
    sp = pw.cheaptrick(x.astype(np.float64), f0, t, SR)
    ap = pw.d4c(x.astype(np.float64), f0, t, SR)
    f0_new = f0 * ratio
    if formant != 1.0:
        # Warp the spectral envelope along frequency by `formant` (1.0 = preserved).
        nfreq = sp.shape[1]
        idx = np.clip((np.arange(nfreq) / formant).astype(int), 0, nfreq - 1)
        sp = np.ascontiguousarray(sp[:, idx])
    y = pw.synthesize(f0_new, sp, ap, SR)
    return y.astype(np.float32), time.perf_counter() - t0


def main() -> None:
    tts = load(folder="models/nano-edge-tts", device="cpu")
    tts._voices["af_erina1"] = torch.load("voice-blends/af_erina1.pt", weights_only=True, map_location="cpu")
    for i, line in enumerate(LINES):
        # speed 0.88 compensates resample tempo; pyworld keeps duration, so render at 1.0 for it
        plain = np.asarray(tts(line, voice="af_erina1", speed=1.0), dtype=np.float32)
        slow = np.asarray(tts(line, voice="af_erina1", speed=0.88), dtype=np.float32)
        variants = {
            "plain": (plain, 0.0),
            "resample115": (resample_up(slow, 1.15), 0.0),
        }
        y, dt = world_shift(plain, 1.15, 1.0)
        variants["world115_f1.0"] = (y, dt)
        y2, dt2 = world_shift(plain, 1.15, 1.07)
        variants["world115_f1.07"] = (y2, dt2)
        for name, (audio, took) in variants.items():
            sf.write(str(OUT / f"{name}_{i}.wav"), audio, SR)
            print(f"line{i} {name:16} F0~{median_f0(audio):4.0f} Hz  ({took:.2f}s) -> {name}_{i}.wav", flush=True)


if __name__ == "__main__":
    main()
