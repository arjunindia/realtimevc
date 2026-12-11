"""Try the latest KVoiceWalk pack in nano-tts: render lines, measure pitch."""
import pathlib
import shutil
import sys

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, "models/nano-edge-tts")
from nano_tts import load  # noqa: E402

SRC = max(pathlib.Path("tools/kvoicewalk/out").rglob("*.pt"), key=lambda p: p.stat().st_mtime)
print("latest pack:", SRC, flush=True)
DEST = pathlib.Path("voice-blends/af_erina1.pt")
OUT = pathlib.Path("voice-blends/walk-test")
OUT.mkdir(parents=True, exist_ok=True)
LINES = [
    "Don't worry, please tell me what you know. This event, I have already searched for answers for a long time.",
    "Hey! I'm Erina. I was just listening to Linkin Park before class.",
    "Oh, stop it, you're going to make me blush.",
]
SR = 24000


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


def main() -> None:
    shutil.copy(SRC, DEST)
    print("copied pack ->", DEST, flush=True)
    tts = load(folder="models/nano-edge-tts", device="cpu")
    tts._voices["af_erina1"] = torch.load(DEST, weights_only=True, map_location="cpu")
    print("pack shape:", tuple(tts._voices["af_erina1"].shape), flush=True)
    for i, line in enumerate(LINES):
        audio = np.asarray(tts(line, voice="af_erina1"), dtype=np.float32)
        path = OUT / f"walk_{i}.wav"
        sf.write(str(path), audio, SR)
        print(f"line {i}: {len(audio)/SR:.1f}s median F0 ~{median_f0(audio):.0f} Hz -> {path}", flush=True)
    base = np.asarray(tts(LINES[1], voice="af_heart"), dtype=np.float32)
    print(f"af_heart same line: median F0 ~{median_f0(base):.0f} Hz (saved walk comparison in voice-blends/)", flush=True)
    sf.write(str(OUT / "heart_ref.wav"), base, SR)


if __name__ == "__main__":
    main()
