"""Drive ParakeetRecognizer like the session does: 200 ms frames of speech, then silence. Print segments."""
import asyncio
import time

import numpy as np
import soundfile as sf

from rtchat_adapters.parakeet import ParakeetRecognizer

FRAME = 3200  # 200 ms at 16 kHz


async def main() -> None:
    wav, sr = sf.read("sample.wav", dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        wav = np.interp(np.arange(int(len(wav) * 16000 / sr)) * (sr / 16000), np.arange(len(wav)), wav).astype(np.float32)
    pcm = (np.clip(wav, -1, 1) * 32767).astype(np.int16).tobytes()
    rec = ParakeetRecognizer()
    await rec.connect()

    got = []

    async def reader():
        async for seg in rec.segments():
            got.append(seg)
            print(f"  [{time.monotonic() - t0:6.2f}s] segment final={seg.final}: {seg.text!r}", flush=True)

    task = asyncio.create_task(reader())
    t0 = time.monotonic()
    for i in range(0, len(pcm), FRAME):
        await rec.send(pcm[i:i + FRAME])
        await asyncio.sleep(0.2)
    print(f"speech sent at {time.monotonic() - t0:.2f}s, now 2 s of silence", flush=True)
    for _ in range(10):
        await rec.send(b"\x00" * FRAME)
        await asyncio.sleep(0.2)
    await rec.close()
    await asyncio.wait_for(task, 5)
    print("finals:", [s.text for s in got if s.final])


asyncio.run(main())
