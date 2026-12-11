"""Time parakeet streaming feeds: how long does each 200 ms frame take to process?"""
import time

import numpy as np
import soundfile as sf

import transcribe_cpp as tc

tc.set_log_callback(None)
MODEL = r"models\parakeet-unified\parakeet-unified-en-0.6b-Q8_0.gguf"
wav, sr = sf.read("sample.wav", dtype="float32")
pcm = np.tile(wav, 3)[:16000 * 14].astype(np.float32)

devs = [d for d in tc.backends() if d.name.startswith("Vulkan0")]
model = tc.Model(MODEL, backend="vulkan", device=devs[0] if devs else None)
session = model.session()

for label, fam in [("(70,2,2) 320ms", tc.ParakeetBufferedStreamOptions(left_ms=5600, chunk_ms=160, right_ms=160)),
                   ("(70,7,7) 1.12s", tc.ParakeetBufferedStreamOptions(left_ms=5600, chunk_ms=560, right_ms=560))]:
    stream = session.stream(family=fam)
    times = []
    t0 = time.perf_counter()
    for i in range(0, len(pcm), 3200):
        t = time.perf_counter()
        stream.feed(pcm[i:i + 3200])
        times.append(time.perf_counter() - t)
    wall = time.perf_counter() - t0
    stream.finalize()
    print(f"{label}: wall {wall:.2f}s for 14s audio | feed 200ms: mean {np.mean(times) * 1000:.0f}ms max {np.max(times) * 1000:.0f}ms | text={stream.text().full[:60]!r}", flush=True)
    stream.reset()

# offline whole-clip cost for comparison
t = time.perf_counter()
out = session.run(pcm).text
print(f"offline 14s clip: {time.perf_counter() - t:.2f}s -> {out[:60]!r}", flush=True)
session.close()
model.close()
