"""TD-PSOLA pitch shift test: pyworld dio pitch marks + numpy PSOLA resynthesis.

Compares against the plain / resample / pyworld renders in voice-blends/pitch2/.
"""
import pathlib
import time

import numpy as np
import pyworld as pw
import soundfile as sf

SR = 24000
OUT = pathlib.Path("voice-blends/pitch2")
LINES = [(OUT / "plain_0.wav"), (OUT / "plain_1.wav")]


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


def psola(x: np.ndarray, ratio: float) -> np.ndarray:
    f0, t = pw.dio(x.astype(np.float64), SR)
    f0 = pw.stonemask(x.astype(np.float64), f0, t, SR)
    # sample-level f0
    centers = (t * SR).astype(int)
    f0s = np.interp(np.arange(len(x)), centers, f0)
    voiced = f0s > 50

    # analysis pitch marks
    marks = []
    p = 0.0
    while p < len(x):
        marks.append(p)
        f = f0s[min(int(p), len(x) - 1)]
        p += SR / f if f > 50 else SR / 100.0
    marks = np.array(marks)

    y = np.zeros(len(x) + 4096)
    wsum = np.zeros(len(x) + 4096)
    s = 0.0
    while s < len(x):
        idx = min(int(s), len(x) - 1)
        f = f0s[idx]
        period = SR / f if f > 50 else SR / 100.0
        eff = ratio if f > 50 else 1.0
        # nearest analysis mark
        j = np.searchsorted(marks, s)
        cand = [marks[min(j, len(marks) - 1)], marks[max(j - 1, 0)]]
        a = min(cand, key=lambda m: abs(m - s))
        win_len = int(round(2 * period))
        a_start = int(round(a - period))
        o_start = int(round(s - period))
        if a_start < 0 or a_start + win_len > len(x) or o_start < 0:
            s += period / eff
            continue
        win = np.hanning(win_len)
        seg = x[a_start:a_start + win_len] * win
        y[o_start:o_start + win_len] += seg
        wsum[o_start:o_start + win_len] += win
        s += period / eff
    nz = wsum > 1e-8
    y[nz] /= wsum[nz]
    return y[:len(x)].astype(np.float32)


def main() -> None:
    for src in LINES:
        x, sr = sf.read(str(src), dtype="float32")
        assert sr == SR
        for ratio in (1.05, 1.08, 1.10):
            t0 = time.perf_counter()
            y = psola(x, ratio)
            took = time.perf_counter() - t0
            tag = str(int(ratio * 100))
            out = OUT / src.name.replace("plain", f"psola{tag}")
            sf.write(str(out), y, SR)
            print(f"{src.name}: psola{tag} F0~{median_f0(y):.0f} Hz ({took:.2f}s) -> {out.name}", flush=True)


if __name__ == "__main__":
    main()
