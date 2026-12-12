"""Capture the first line's /tts URL from a live call, keep the call open ~75s.

Used to time browser <audio> buffering against the streaming endpoint:
the URL is written to %TEMP%/opencode/line-url.txt for the agent to pick up.
"""
import asyncio
import json
import pathlib
import time

import websockets

OUT = pathlib.Path.home() / "AppData/Local/Temp/opencode/line-url.txt"
OUT.parent.mkdir(parents=True, exist_ok=True)


async def main() -> None:
    async with websockets.connect("ws://127.0.0.1:8080/ws", max_size=None) as ws:
        await ws.send(json.dumps({"type": "start", "profile": "erina", "language": "en"}))
        got = asyncio.Event()

        async def reader():
            async for msg in ws:
                if isinstance(msg, bytes):
                    continue
                e = json.loads(msg)
                if e.get("type") == "line":
                    print("line:", e.get("text"), e.get("audio"), flush=True)
                    OUT.write_text(e.get("audio") or "", encoding="utf-8")
                    got.set()
                    await ws.send(json.dumps({"type": "playback", "state": "playing"}))

        task = asyncio.create_task(reader())
        try:
            await asyncio.wait_for(got.wait(), 60)
        except asyncio.TimeoutError:
            print("no line within 60s", flush=True)
            return
        print("captured, holding call open 75s", flush=True)
        await asyncio.sleep(75)
        task.cancel()


if __name__ == "__main__":
    asyncio.run(main())
