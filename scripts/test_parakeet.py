"""Try parakeet-unified-en-0.6b: offline on sample.wav, then streaming (default and low-latency)."""
import time

import numpy as np
import soundfile as sf

import transcribe_cpp as tc

tc.set_log_callback(None)
MODEL = r"models\parakeet-unified\parakeet-unified-en-0.6b-Q8_0.gguf"


def pcm16k(path: str) -> np.ndarray:
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        wav = np.interp(np.arange(int(len(wav) * 16000 / sr)) * (sr / 16000), np.arange(len(wav)), wav)
    return wav.astype(np.float32)


def main() -> None:
    pcm = pcm16k("sample.wav")
    model = tc.Model(MODEL)

    s = model.session()
    t = time.perf_counter()
    print(f"OFFLINE ({time.perf_counter() - t:.2f}s): {s.run(pcm).text!r}", flush=True)
    s.close()

    s2 = model.session()
    runs = [("default", None),
            ("buffered 320ms", tc.ParakeetBufferedStreamOptions(left_ms=5600, chunk_ms=160, right_ms=160))]
    for label, family in runs:
        stream = s2.stream(family=family) if family is not None else s2.stream()
        t0 = time.perf_counter()
        for i in range(0, len(pcm), 8000):          # 500 ms feeds
            upd = stream.feed(pcm[i:i + 8000])
            if upd.result_changed:
                txt = stream.text()
                print(f"  {label} [{time.perf_counter() - t0:6.2f}s] committed={txt.committed!r} tentative={txt.tentative!r}", flush=True)
        stream.finalize()
        print(f"  {label} FINAL ({time.perf_counter() - t0:.2f}s): {stream.text().full!r}", flush=True)
        stream.reset()
    s2.close()
    model.close()


if __name__ == "__main__":
    main()
