"""Whistle on bench clips + sample.wav: text accuracy and latency."""
import json
import pathlib
import time

import cactus

CLIPS = pathlib.Path("bench-clips")
cases = json.loads((CLIPS / "cases.json").read_text(encoding="utf-8"))
cases.append({"id": "sample", "text": "Hey! I am Erina. It is really nice to meet you. Do you like Linkin Park?", "file": "../sample.wav"})

for case in cases:
    path = str(CLIPS / case["file"]) if not case["file"].startswith("../") else case["file"]
    t = time.perf_counter()
    try:
        out = cactus.transcribe(path, language="en")
        print(f"{case['id']:16} ({time.perf_counter() - t:.2f}s) expect={case['text'][:45]!r}")
        print(f"{'':16} got   ={out.get('text')!r} lang={out.get('language')} ms={out.get('milliseconds_to_first_token')} tok/s={out.get('tokens_per_second')}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"{case['id']:16} ERROR {type(exc).__name__}: {exc}", flush=True)
