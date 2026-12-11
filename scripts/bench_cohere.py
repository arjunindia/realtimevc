"""Cohere Transcribe 2.0 Nano via transcribe.cpp: bench-clips accuracy + latency.

Backends: try Vulkan (RTX 2050) then CUDA then CPU auto. Styles: verbatim + clean.
"""
import json
import pathlib
import time

import numpy as np
import soundfile as sf

import transcribe_cpp as tc

tc.set_log_callback(None)
MODEL = r"models\cohere-nano\cohere-transcribe-2.0-nano-Q8_0.gguf"
CLIPS = pathlib.Path("bench-clips")


def pcm16k(path: str) -> np.ndarray:
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        wav = np.interp(np.arange(int(len(wav) * 16000 / sr)) * (sr / 16000), np.arange(len(wav)), wav)
    return wav.astype(np.float32)


def main() -> None:
    devices = tc.backends()
    vulkan = next((d for d in devices if d.name.startswith("Vulkan0")), None)
    model = tc.Model(MODEL, backend="vulkan" if vulkan else "auto", device=vulkan)
    print("capabilities:", model.capabilities, flush=True)
    session = model.session()

    cases = json.loads((CLIPS / "cases.json").read_text(encoding="utf-8"))
    cases.append({"id": "sample", "text": "Hey! I am Erina. It is really nice to meet you. Do you like Linkin Park?", "file": "../sample.wav"})

    for case in cases:
        path = str(CLIPS / case["file"]) if not case["file"].startswith("../") else "sample.wav"
        pcm = pcm16k(path)
        row = [case["id"]]
        for style in ("verbatim", "clean"):
            t = time.perf_counter()
            try:
                out = session.run(pcm, language="en", transcript_style=style)
                row.append(f"{style} ({time.perf_counter() - t:.2f}s): {out.text!r}")
            except Exception as exc:  # noqa: BLE001
                row.append(f"{style}: ERROR {type(exc).__name__}: {exc}")
        print(" | ".join(row), flush=True)

    session.close()
    model.close()


if __name__ == "__main__":
    main()
