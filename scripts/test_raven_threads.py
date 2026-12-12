"""Quick thread-count sweep for the raven Python driver (text0, userclip voice)."""
import sys
import time

import numpy as np
import onnxruntime as ort

sys.path.insert(0, "tools/pocket-tts-raven")
from pocket_tts_onnx import PocketTTSOnnx  # noqa: E402

TEXT = "Hey! I'm Erina. I was just listening to Linkin Park before class."
VOICE = "tools/kvoicewalk/target24.wav"


def make_opts(n):
    def _opts(self):
        o = ort.SessionOptions()
        o.intra_op_num_threads = n
        o.inter_op_num_threads = 1
        return o

    return _opts


for threads in (4, 8, 12):
    PocketTTSOnnx._make_session_options = make_opts(threads)
    tts = PocketTTSOnnx(
        models_dir="tools/pocket-tts-raven/onnx",
        language="english_2026-04",
        precision="int8",
        device="cpu",
    )
    # warm voice encode
    tts.generate(TEXT, voice=VOICE)
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        x = tts.generate(TEXT, voice=VOICE)
        times.append(time.perf_counter() - t0)
    dur = len(x) / 24000
    print(f"threads={threads:2d} wall={np.median(times):.2f}s audio={dur:.2f}s "
          f"RTF={np.median(times) / dur:.3f}", flush=True)
    del tts
