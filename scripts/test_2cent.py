"""2cent server smoke test: erina (cloned from user clip) vs default voice."""
import pathlib
import time

import httpx
import numpy as np
import soundfile as sf

OUT = pathlib.Path("voice-blends/2cent-test")
OUT.mkdir(parents=True, exist_ok=True)
TEXT = "Hey! I'm Erina. I was just listening to Linkin Park before class. Oh, stop it, you're going to make me blush."


def median_f0(x: np.ndarray, sr: int = 24000) -> float:
    frame, hop = 1024, 512
    vals = []
    for i in range(0, len(x) - frame, hop):
        f = x[i:i + frame] * np.hanning(frame)
        if np.sqrt(np.mean(f ** 2)) < 0.02:
            continue
        c = np.correlate(f, f, mode="full")[frame - 1:]
        lo, hi = int(sr / 400), int(sr / 80)
        lag = lo + int(np.argmax(c[lo:hi]))
        if c[lag] > 0.3 * c[0]:
            vals.append(sr / lag)
    return float(np.median(vals)) if vals else 0.0


def main() -> None:
    for voice in ("erina", "default"):
        body = {"model": "tts-1", "voice": voice, "input": TEXT, "response_format": "wav"}
        t = time.perf_counter()
        r = httpx.post("http://127.0.0.1:8090/v1/audio/speech", json=body, timeout=180)
        took = time.perf_counter() - t
        path = OUT / f"{voice}.wav"
        path.write_bytes(r.content)
        x, sr = sf.read(str(path), dtype="float32")
        print(f"{voice}: HTTP {r.status_code} {took:.2f}s {len(r.content)}B audio={len(x)/sr:.1f}s F0~{median_f0(x, sr):.0f}Hz -> {path}", flush=True)


if __name__ == "__main__":
    main()
