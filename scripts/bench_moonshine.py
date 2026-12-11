"""Raw feed latency: moonshine-streaming-medium vs nemotron-en, back-to-back feeds."""
import time

import numpy as np
import soundfile as sf

import transcribe_cpp as tc

tc.set_log_callback(None)
wav, sr = sf.read("sample.wav", dtype="float32")
pcm = np.tile(wav, 3)[:16000 * 14].astype(np.float32)
devs = [d for d in tc.backends() if d.name.startswith("Vulkan0")]


def bench(label, path, family):
    model = tc.Model(path, backend="vulkan", device=devs[0] if devs else None)
    session = model.session()
    stream = session.stream(family=family)
    times = []
    t0 = time.perf_counter()
    for i in range(0, len(pcm), 3200):
        t = time.perf_counter()
        stream.feed(pcm[i:i + 3200])
        times.append(time.perf_counter() - t)
    wall = time.perf_counter() - t0
    pre = stream.text().full
    stream.finalize()
    final = stream.text().full
    print(f"{label}: wall {wall:.2f}s/14s | feed200ms mean {np.mean(times) * 1000:.0f}ms max {np.max(times) * 1000:.0f}ms", flush=True)
    print(f"   pre-final: {pre[:90]!r}", flush=True)
    print(f"   final:     {final[:90]!r}", flush=True)
    stream.reset()
    session.close()
    model.close()


bench("moonshine-medium", r"models\moonshine-streaming-medium\moonshine-streaming-medium-Q8_0.gguf",
      tc.MoonshineStreamingOptions())
bench("nemotron-en R=6", r"models\nemotron-streaming\nemotron-speech-streaming-en-0.6b-Q8_0.gguf",
      tc.ParakeetStreamOptions(att_context_right=6))
