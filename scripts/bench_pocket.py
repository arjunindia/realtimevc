"""Pocket-TTS (PyO3/Rust) RTF bench vs nano-tts, same texts.

Voices: predefined 'alba' embedding (public repo) and the user's 24kHz target clip.
Note: local config currently points at the public without-voice-cloning weights, so
RTF is representative but wav-clone quality is NOT (needs gated kyutai/pocket-tts
weights + HF_TOKEN). RTF = wall_time / audio_duration (lower is better; <1 = faster
than realtime). The bindings' generate() is whole-utterance (no streaming API).
"""
import pathlib
import sys
import time

import numpy as np
import soundfile as sf

SR = 24000
OUT = pathlib.Path("voice-blends/pocket-test")
OUT.mkdir(parents=True, exist_ok=True)
TEXTS = [
    "Hey! I'm Erina. I was just listening to Linkin Park before class.",
    "Oh, stop it, you're going to make me blush. By the way, did you finish "
    "that essay for Professor Hartley? She said the deadline moved up to "
    "Friday, and honestly I think she's testing how we handle pressure.",
]
USER_CLIP = "tools/kvoicewalk/target24.wav"  # 24kHz mono copy of the user's clip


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


def bench_pocket() -> None:
    import pocket_tts_bindings
    from huggingface_hub import hf_hub_download

    t0 = time.perf_counter()
    model = pocket_tts_bindings.PyTTSModel.load("b6369a24")
    print(f"pocket load: {time.perf_counter() - t0:.2f}s", flush=True)
    alba = hf_hub_download(
        repo_id="kyutai/pocket-tts-without-voice-cloning",
        filename="embeddings/alba.safetensors",
    )
    voices = [("alba", alba), ("userclip", USER_CLIP)]
    for vname, vpath in voices:
        for ti, text in enumerate(TEXTS):
            for rep in range(2):
                t0 = time.perf_counter()
                try:
                    audio = model.generate(text, vpath)
                except Exception as e:  # noqa: BLE001
                    print(f"pocket {vname} text{ti} rep{rep}: FAILED {e}", flush=True)
                    break
                took = time.perf_counter() - t0
                x = np.asarray(audio, dtype=np.float32)
                dur = len(x) / SR
                tag = f"pocket_{vname}_{ti}_r{rep}"
                sf.write(str(OUT / f"{tag}.wav"), x, SR)
                print(f"{tag:24} wall={took:5.2f}s audio={dur:5.2f}s RTF={took / dur:.3f} "
                      f"F0~{median_f0(x):.0f}Hz", flush=True)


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
    bench_pocket()
    bench_nano()
    print("samples in", OUT)


if __name__ == "__main__":
    main()
