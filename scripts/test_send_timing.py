"""Time each send() call while the worker is feeding."""
import asyncio
import time

import numpy as np
import soundfile as sf

from rtchat_adapters.parakeet import ParakeetRecognizer

FRAME = 3200


async def main() -> None:
    wav, sr = sf.read("sample.wav", dtype="float32")
    pcm = (np.clip(wav, -1, 1) * 32767).astype(np.int16).tobytes()
    rec = ParakeetRecognizer()
    await rec.connect()
    t0 = time.monotonic()
    for n, i in enumerate(range(0, len(pcm), FRAME)):
        t = time.perf_counter()
        await rec.send(pcm[i:i + FRAME])
        send_ms = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        await asyncio.sleep(0.2)
        print(f"frame {n}: send {send_ms:.1f}ms sleep {(time.perf_counter() - t) * 1000:.0f}ms elapsed {time.monotonic() - t0:.2f}s q={rec._in.qsize()}", flush=True)
    await rec.close()


asyncio.run(main())
