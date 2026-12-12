"""Raven adapter streaming test: time-to-first-chunk + total, warm and cold voice."""
import asyncio
import time

from rtchat_adapters.raven_tts import make_raven_tts

LINE = "Hey! I'm Erina. I was just listening to Linkin Park before class."


async def run(tag: str, synth) -> None:
    t0 = time.perf_counter()
    first = None
    nbytes = 0
    chunks = 0
    async for chunk in synth.audio(LINE):
        if first is None and chunks > 0:
            first = time.perf_counter() - t0
        chunks += 1
        nbytes += len(chunk)
    took = time.perf_counter() - t0
    samples = (nbytes - 44) // 2
    print(f"{tag}: first_audio={first if first is None else round(first, 2)}s "
          f"total={took:.2f}s chunks={chunks} audio={samples / 24000:.2f}s "
          f"RTF={took / (samples / 24000):.3f}", flush=True)


async def main() -> None:
    synth = make_raven_tts(voice="erina")
    await run("cold ", synth)
    await run("warm ", synth)


if __name__ == "__main__":
    asyncio.run(main())
