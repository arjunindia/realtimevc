"""Debug parakeet streaming: does anything commit at all?"""
import numpy as np
import soundfile as sf

import transcribe_cpp as tc

tc.set_log_callback(None)
MODEL = r"models\parakeet-unified\parakeet-unified-en-0.6b-Q8_0.gguf"
wav, sr = sf.read("sample.wav", dtype="float32")
pcm = np.tile(wav, 4)[:16000 * 19].astype(np.float32)

model = tc.Model(MODEL)
session = model.session()

for label, kwargs in [("default", {}),
                      ("commit=all", {"commit_policy": "all"}),
                      ("buffered (70,2,2) + commit=all", {"family": tc.ParakeetBufferedStreamOptions(left_ms=5600, chunk_ms=160, right_ms=160), "commit_policy": "all"})]:
    stream = session.stream(**kwargs)
    print(f"== {label} ==", flush=True)
    for i in range(0, len(pcm), 8000):
        u = stream.feed(pcm[i:i + 8000])
        if i % 32000 == 0 or u.result_changed:
            t = stream.text()
            print(f"  {i // 16000:2d}s rc={u.result_changed} cc={u.committed_changed} tc={u.tentative_changed} "
                  f"fin={u.is_final} state={stream.state} full={t.full!r} committed={t.committed!r}", flush=True)
        if stream.state != "active":
            break
    u = stream.finalize()
    t = stream.text()
    print(f"  FINAL rc={u.result_changed} state={stream.state} full={t.full!r} committed={t.committed!r} err={stream.last_status}", flush=True)
    stream.reset()

session.close()
model.close()
