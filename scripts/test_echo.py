"""Echo test: render a line with the TTS (registers it as spoken), then feed that same
audio into the recognizer as microphone input. Nothing should come out. Different
speech fed afterwards should pass through."""
import asyncio
import time

import numpy as np
import soundfile as sf

from rtchat_adapters.nano_tts import NanoTtsSynth
from rtchat_adapters.parakeet import ParakeetRecognizer

FRAME = 3200  # samples = 200 ms at 16 kHz


def pcm16k(path: str) -> bytes:
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        wav = np.interp(np.arange(int(len(wav) * 16000 / sr)) * (sr / 16000), np.arange(len(wav)), wav).astype(np.float32)
    return (np.clip(wav, -1, 1) * 32767).astype(np.int16).tobytes()


async def feed(rec: ParakeetRecognizer, pcm: bytes, realtime: bool = True) -> None:
    for i in range(0, len(pcm), FRAME * 2):
        await rec.send(pcm[i:i + FRAME * 2])
        if realtime:
            await asyncio.sleep(0.2)
    for _ in range(6):
        await rec.send(b"\x00" * FRAME * 2)
        if realtime:
            await asyncio.sleep(0.2)


async def main() -> None:
    rec = ParakeetRecognizer()
    await rec.connect()

    synth = NanoTtsSynth(voice="af_heart")
    wav = b"".join([c async for c in synth.audio("Hey there, I was just wondering if you wanted to grab coffee later today?")])
    open("echo_line.wav", "wb").write(wav)
    print(f"rendered spoken line: {len(wav)} bytes (registered as spoken)", flush=True)
    got = []

    async def reader():
        async for seg in rec.segments():
            got.append(seg)
            print(f"  segment final={seg.final}: {seg.text!r}", flush=True)

    task = asyncio.create_task(reader())
    print("feeding the agent's own line back as microphone echo...", flush=True)
    await feed(rec, pcm16k("echo_line.wav"), realtime=False)
    await asyncio.sleep(2)
    echo_leaks = [s for s in got if s.final]
    print(f"echo finals leaked: {echo_leaks}", flush=True)

    print("now feeding different speech (sample.wav)...", flush=True)
    got.clear()
    await feed(rec, pcm16k("sample.wav"), realtime=False)
    await asyncio.sleep(2)
    print(f"different-speech finals: {[s.text for s in got if s.final]}", flush=True)
    await rec.close()
    await asyncio.wait_for(task, 5)


asyncio.run(main())
