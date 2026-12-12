"""Raven adapter smoke test: profile voice (erina) + live RAVEN_VOICE env override."""
import os
import pathlib
import shutil
import time

import numpy as np
import soundfile as sf

from rtchat_adapters.raven_tts import make_raven_tts, resolve_voice

LINE = "Hey! I'm Erina. I was just listening to Linkin Park before class."
OUT = pathlib.Path("voice-blends/raven-test")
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


def render(tag, synth):
    t0 = time.perf_counter()
    wav = synth._render(LINE)
    took = time.perf_counter() - t0
    data, sr = sf.read(__import__("io").BytesIO(wav), dtype="float32")
    path = OUT / f"adapter_{tag}.wav"
    sf.write(str(path), data, sr)
    print(f"{tag:28} wall={took:.2f}s audio={len(data)/sr:.2f}s F0~{median_f0(data):.0f}Hz -> {path}", flush=True)


def main() -> None:
    print("resolve erina ->", resolve_voice("erina"), flush=True)
    render("erina_profile", make_raven_tts(voice="erina"))
    # second clone via live env override (what Settings -> Voice does)
    shutil.copy("tools/pocket-tts-raven/voices/example.wav", "voices/envtest.wav")
    os.environ["RAVEN_VOICE"] = "envtest"
    try:
        print("resolve envtest ->", resolve_voice(os.environ["RAVEN_VOICE"]), flush=True)
        render("env_override", make_raven_tts(voice="erina"))  # env must win over profile
    finally:
        del os.environ["RAVEN_VOICE"]
        pathlib.Path("voices/envtest.wav").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
