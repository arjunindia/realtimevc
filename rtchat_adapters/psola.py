"""TD-PSOLA pitch shifting with pyworld pitch marks.

Copies pitch-period windows from the original waveform at shifted spacing, so formants
and duration are preserved and the result keeps the source's naturalness (unlike a
vocoder resynthesis). Unvoiced regions (no reliable F0) are copied at original spacing.
"""
from __future__ import annotations

import numpy as np
import pyworld as pw


def shift_pitch(x: np.ndarray, ratio: float, sample_rate: int = 24000) -> np.ndarray:
    if ratio == 1.0 or not len(x):
        return x
    f0, t = pw.dio(x.astype(np.float64), sample_rate)
    f0 = pw.stonemask(x.astype(np.float64), f0, t, sample_rate)
    centers = (t * sample_rate).astype(int)
    f0s = np.interp(np.arange(len(x)), centers, f0)

    marks = []
    p = 0.0
    while p < len(x):
        marks.append(p)
        f = f0s[min(int(p), len(x) - 1)]
        p += sample_rate / f if f > 50 else sample_rate / 100.0
    marks = np.array(marks)

    y = np.zeros(len(x) + 4096)
    wsum = np.zeros(len(x) + 4096)
    s = 0.0
    while s < len(x):
        f = f0s[min(int(s), len(x) - 1)]
        voiced = f > 50
        period = sample_rate / f if voiced else sample_rate / 100.0
        eff = ratio if voiced else 1.0
        j = np.searchsorted(marks, s)
        cand = [marks[min(j, len(marks) - 1)], marks[max(j - 1, 0)]]
        a = min(cand, key=lambda m: abs(m - s))
        win_len = int(round(2 * period))
        a_start = int(round(a - period))
        o_start = int(round(s - period))
        if a_start >= 0 and a_start + win_len <= len(x) and o_start >= 0:
            win = np.hanning(win_len)
            y[o_start:o_start + win_len] += x[a_start:a_start + win_len] * win
            wsum[o_start:o_start + win_len] += win
        s += period / eff
    nz = wsum > 1e-8
    y[nz] /= wsum[nz]
    return y[:len(x)].astype(np.float32)
