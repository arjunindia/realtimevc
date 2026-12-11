"""Pitch ladder for Erina: stock high voices, style extrapolations toward af_sky,
and resample-up variants of af_heart. Reports a rough median F0 per candidate."""
import pathlib
import sys

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, "models/nano-edge-tts")
from nano_tts import load  # noqa: E402

OUT = pathlib.Path("voice-blends/pitch")
OUT.mkdir(parents=True, exist_ok=True)
LINES = [
    "Hey! I'm Erina. I was just listening to Linkin Park before class.",
    "Oh, stop it, you're going to make me blush.",
]
SR = 24000


def median_f0(x: np.ndarray) -> float:
    """Crude autocorrelation pitch per 40 ms frame; median over voiced frames."""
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
    """Play back faster: pitch and tempo both by `ratio` (chipmunk-lite)."""
    n = int(len(x) / ratio)
    return np.interp(np.arange(n) * ratio, np.arange(len(x)), x).astype(np.float32)


def main() -> None:
    tts = load(folder="models/nano-edge-tts", device="cpu")
    heart, bella, sky = tts.voice("af_heart"), tts.voice("af_bella"), tts.voice("af_sky")

    def extrap(base, other, k):
        return (base.float() + k * (other.float() - base.float())).to(base.dtype)

    style_candidates = {
        "stock_sky": sky,
        "stock_bella": bella,
        "sky_x15": extrap(heart, sky, 1.5),
        "sky_x20": extrap(heart, sky, 2.0),
        "bella_sky_x12": extrap(bella, sky, 1.2),
    }
    for name, pack in style_candidates.items():
        torch.save(pack, OUT / f"{name}.pt")
        tts._voices[f"af_{name}"] = pack
        f0s = []
        for i, line in enumerate(LINES):
            audio = np.asarray(tts(line, voice=f"af_{name}"), dtype=np.float32)
            sf.write(str(OUT / f"{name}_{i}.wav"), audio, SR)
            f0s.append(median_f0(audio))
        print(f"{name:16} median F0 ~{np.mean(f0s):5.0f} Hz", flush=True)

    for name, ratio in (("heart_up12", 1.12), ("heart_up18", 1.18), ("heart_up25", 1.25)):
        f0s = []
        for i, line in enumerate(LINES):
            audio = resample_up(np.asarray(tts(line, voice="af_heart"), dtype=np.float32), ratio)
            sf.write(str(OUT / f"{name}_{i}.wav"), audio, SR)
            f0s.append(median_f0(audio))
        print(f"{name:16} median F0 ~{np.mean(f0s):5.0f} Hz (resample x{ratio}, tempo up too)", flush=True)

    base_f0 = median_f0(np.asarray(tts(LINES[0], voice="af_heart"), dtype=np.float32))
    print(f"af_heart (current) ~{base_f0:.0f} Hz")


if __name__ == "__main__":
    main()
