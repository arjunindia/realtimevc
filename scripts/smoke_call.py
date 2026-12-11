"""A headless call: send sample.wav (as the microphone) over the WebSocket and print what the server sends back.

    .venv\\Scripts\\python.exe scripts\\smoke_call.py        (server on :8080, LLM on :8081)
"""
from __future__ import annotations

import asyncio
import json
import sys

import numpy as np
import soundfile as sf
import websockets
import httpx

WS = "ws://127.0.0.1:8080/ws"
SR = 16000
FRAME = SR * 2 // 5          # 200 ms of PCM16


def mic_pcm(path: str) -> bytes:
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != SR:
        x = np.interp(np.arange(int(len(wav) * SR / sr)) * (sr / SR), np.arange(len(wav)), wav)
        wav = x.astype(np.float32)
    return (np.clip(wav, -1, 1) * 32767).astype(np.int16).tobytes()


async def main(path: str) -> None:
    pcm = mic_pcm(path)
    lines = []
    async with websockets.connect(WS, max_size=None) as ws:
        await ws.send(json.dumps({"type": "start", "profile": "erina", "language": "en"}))

        idle_task = None

        async def reader():
            nonlocal idle_task
            try:
                async for msg in ws:
                    if isinstance(msg, bytes):
                        continue
                    e = json.loads(msg)
                    t = e.get("type")
                    if t in ("line", "listen"):
                        print(f"[{t}] {e.get('text')!r}", flush=True)
                        if t == "line":
                            lines.append(e)
                            await ws.send(json.dumps({"type": "playback", "state": "playing"}))
                            if idle_task:
                                idle_task.cancel()
                            dur = max(1.5, len((e.get("text") or "").split()) * 0.45)

                            async def _idle(dur=dur):
                                await asyncio.sleep(dur)
                                await ws.send(json.dumps({"type": "playback", "state": "idle"}))

                            idle_task = asyncio.create_task(_idle())
                    elif t in ("user", "decision", "pace", "error", "hangup", "stop", "finish_line", "persona"):
                        print(f"[{t}] {json.dumps(e, ensure_ascii=False)[:300]}", flush=True)
                    if t == "hangup":
                        return
            except websockets.ConnectionClosed:
                return

        task = asyncio.create_task(reader())
        lead = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
        if lead:
            print(f"(waiting {lead:.0f} s before speaking)", flush=True)
            await asyncio.sleep(lead)
        for i in range(0, len(pcm), FRAME):
            await ws.send(pcm[i:i + FRAME])
            await asyncio.sleep(0.2)
        for _ in range(10):                      # two seconds of quiet after the words
            await ws.send(b"\x00" * FRAME)
            await asyncio.sleep(0.2)
        await asyncio.sleep(15)
        await ws.close()
        await asyncio.wait_for(task, 5)

    for line in lines:
        async with httpx.AsyncClient(timeout=180) as http:
            r = await http.get(f"http://127.0.0.1:8080/tts/{line['id']}")
            print(f"audio {line['id']}: HTTP {r.status_code}, {len(r.content)} bytes, {r.headers.get('content-type')}", flush=True)
            open(f"line-{line['id']}.wav", "wb").write(r.content)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "sample.wav"))
