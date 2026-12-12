"""PocketTTS-RAVEN Python/ONNX driver RTF bench vs nano-tts, same texts.

Uses the ORIGINAL (unrewritten) int8 bundle via pocket_tts_onnx.py on CPU EP.
Note: the delta-KV/custom-op graphs need the native C++ driver; this measures
stock-ORT pocket-tts speed on this CPU. Servers are down right now (post-restart),
so CPU is uncontended.
"""
import pathlib
import sys
import time

import numpy as np
import soundfile as sf

SR = 24000
OUT = pathlib.Path("voice-blends/raven-test")
OUT.mkdir(parents=True, exist_ok=True)
TEXTS = [
    "Hey! I'm Erina. I was just listening to Linkin Park before class.",
    "Oh, stop it, you're going to make me blush. By the way, did you finish "
    "that essay for Professor Hartley? She said the deadline moved up to "
    "Friday, and honestly I think she's testing how we handle pressure.",
]
VOICES = [
    ("example", "tools/pocket-tts-raven/voices/example.wav"),
    ("userclip", "tools/kvoicewalk/target24.wav"),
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


def bench_raven() -> None:
    sys.path.insert(0, "tools/pocket-tts-raven")
    from pocket_tts_onnx import PocketTTSOnnx

    t0 = time.perf_counter()
    tts = PocketTTSOnnx(
        models_dir="tools/pocket-tts-raven/onnx",
        language="english_2026-04",
        precision="int8",
        device="cpu",
    )
    print(f"raven load: {time.perf_counter() - t0:.2f}s providers={tts.providers}", flush=True)
    for vname, vpath in VOICES:
        for ti, text in enumerate(TEXTS):
            for rep in range(2):
                t0 = time.perf_counter()
                x = np.asarray(tts.generate(text, voice=vpath), dtype=np.float32)
                took = time.perf_counter() - t0
                dur = len(x) / SR
                tag = f"raven_{vname}_{ti}_r{rep}"
                if len(x):
                    sf.write(str(OUT / f"{tag}.wav"), x, SR)
                print(f"{tag:24} wall={took:5.2f}s audio={dur:5.2f}s "
                      f"RTF={took / dur if dur else -1:.3f} F0~{median_f0(x) if len(x) else 0:.0f}Hz",
                      flush=True)
        # streaming: time to first chunk
        t0 = time.perf_counter()
        first = None
        n = 0
        for chunk in tts.stream(TEXTS[0], voice=vpath):
            if first is None:
                first = time.perf_counter() - t0
            n += len(chunk)
        took = time.perf_counter() - t0
        print(f"raven_{vname}_stream      first_chunk={first:.2f}s total={took:.2f}s "
              f"audio={n / SR:.2f}s RTF={took / (n / SR):.3f}", flush=True)


def bench_nano() -> None:
    import torch

    sys.path.insert(0, "models/nano-edge-tts")
    from nano_tts import load

    tts = load(folder="models/nano-edge-tts", device="cpu")
    tts._voices["af_erina1"] = torch.load(
        "voice-blends/af_erina1.pt", weights_only=True, map_location="cpu"
    )
    for ti, text in enumerate(TEXTS):
        for rep in range(2):
            t0 = time.perf_counter()
            x = np.asarray(tts(text, voice="af_erina1", speed=1.0), dtype=np.float32)
            took = time.perf_counter() - t0
            dur = len(x) / SR
            print(f"{'nano_af_erina1':24} text{ti} rep{rep} wall={took:5.2f}s "
                  f"audio={dur:5.2f}s RTF={took / dur:.3f} F0~{median_f0(x):.0f}Hz", flush=True)


def main() -> None:
    bench_raven()
    bench_nano()
    print("samples in", OUT)


if __name__ == "__main__":
    main()
