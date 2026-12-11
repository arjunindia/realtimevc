"""2cent streaming latency: time to first PCM chunk and sustained rate."""
import time

import httpx

TEXT = "Hey! I'm Erina. I was just listening to Linkin Park before class. Oh, stop it, you're going to make me blush."
body = {"model": "tts-1", "voice": "erina", "input": TEXT, "response_format": "pcm"}

t0 = time.perf_counter()
first = None
nbytes = 0
with httpx.stream("POST", "http://127.0.0.1:8090/v1/audio/speech", json=body, timeout=300) as r:
    print("status", r.status_code, flush=True)
    for chunk in r.iter_bytes(4096):
        if first is None:
            first = time.perf_counter() - t0
            print(f"first chunk at {first:.2f}s", flush=True)
        nbytes += len(chunk)
took = time.perf_counter() - t0
audio_s = nbytes / 2 / 24000
print(f"total {took:.2f}s for {audio_s:.1f}s audio (RTF {audio_s / took:.2f}x) first={first}")
