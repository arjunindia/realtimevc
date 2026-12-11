"""Compare the walk's teacher-rendered wav vs our nano render of the same pack: F0 + intelligibility via Cohere."""
import pathlib

import numpy as np
import soundfile as sf
import transcribe_cpp as tc

tc.set_log_callback(None)
SR = 24000
TARGET = "Don't worry, please tell me what you know. This event, I have already searched for answers for a long time."


def median_f0(x: np.ndarray, sr: int) -> float:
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


def pcm16k(x: np.ndarray, sr: int) -> np.ndarray:
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != 16000:
        x = np.interp(np.arange(int(len(x) * 16000 / sr)) * (sr / 16000), np.arange(len(x)), x)
    return x.astype(np.float32)


def main() -> None:
    teacher = max(pathlib.Path("tools/kvoicewalk/out").rglob("*_target24.wav"), key=lambda p: p.stat().st_mtime)
    print("teacher wav:", teacher, flush=True)
    devs = [d for d in tc.backends() if d.name.startswith("Vulkan0")]
    model = tc.Model(r"models\cohere-nano\cohere-transcribe-2.0-nano-Q8_0.gguf", backend="vulkan", device=devs[0] if devs else None)
    session = model.session()
    for label, path in [("teacher (full Kokoro)", str(teacher)), ("nano (ours)", "voice-blends/walk-test/walk_0.wav"), ("af_heart_ref", "voice-blends/walk-test/heart_ref.wav")]:
        x, sr = sf.read(path, dtype="float32")
        f0 = median_f0(x, sr)
        text = session.run(pcm16k(x, sr), language="en", transcript_style="verbatim").text
        print(f"{label:22} F0~{f0:4.0f} Hz  transcript: {text!r}", flush=True)
    print("intended:                  ", repr(TARGET))
    session.close()
    model.close()


if __name__ == "__main__":
    main()
