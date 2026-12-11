"""How jevos scales on a real turn request: full vs trimmed state/options/pace questions."""
import glob
import json
import os
import time

import httpx

from rtchat_adapters.julia_judge import _question, state_text

entry = None
for log in sorted(glob.glob("runs/*.jsonl"), key=os.path.getmtime, reverse=True):
    for line in open(log, encoding="utf-8"):
        e = json.loads(line)
        if e.get("event") == "judge" and e.get("purpose") == "turn":
            entry = e
    if entry:
        break

state, qs = entry["state"], entry["questions"]


def timed(label, state, qs):
    t = time.perf_counter()
    r = httpx.post("http://127.0.0.1:8017/v1/systemone",
                   json={"model": "jev-latest", "state": state, "questions": qs}, timeout=180)
    took = time.perf_counter() - t
    tokens = r.json().get("usage", {}).get("input_tokens")
    print(f"{label:34} {r.status_code} {took:5.2f}s tokens={tokens}", flush=True)


timed("full", state, qs)
s16 = state_text(state, 1600)
timed("state 1600", s16, qs)
q_clip = {k: _question(k, q) for k, q in qs.items()}
q_clip = {k: v for k, v in q_clip.items() if v}
timed("state 1600 + clipped options", s16, q_clip)
q_nopace = {k: v for k, v in q_clip.items() if not k.startswith("pace_")}
timed("state 1600 + clip + no pace", s16, q_nopace)
timed("state 800 + clip + no pace", state_text(state, 800), q_nopace)
