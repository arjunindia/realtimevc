import glob
import json
import os

f = max(glob.glob("runs/*.jsonl"), key=os.path.getmtime)
print(f)
for line in open(f, encoding="utf-8"):
    e = json.loads(line)
    if e.get("event") == "judge" and e.get("purpose") == "floor":
        probs = e.get("answers", {}).get("floor", {})
        top = max(probs, key=probs.get) if probs else "-"
        heard = (e.get("now") or {}).get("heard", "")
        state = e.get("state") or ""
        tail = state[-160:].replace("\n", " / ") if isinstance(state, str) else str(state)[:160]
        print(f"at={e['at']:6.1f} ms={e.get('ms')} top={top} heard={heard[:60]!r}")
        print(f"    state-tail: {tail!r}")
    elif e.get("event") == "send" and e.get("type") == "decision":
        print(f"   {e['at']:6.1f} decision {e.get('what')} {e.get('action')}")
