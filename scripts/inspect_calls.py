import glob
import json
import os
import sys

files = sorted(glob.glob("runs/*.jsonl"), key=os.path.getmtime, reverse=True)[:2]
for f in files:
    print("==", f)
    for line in open(f, encoding="utf-8"):
        e = json.loads(line)
        ev = e.get("event")
        if ev == "judge" and e.get("purpose") in ("floor", "turn"):
            probs = e.get("answers", {})
            tops = {}
            for k, v in probs.items():
                if isinstance(v, dict) and v:
                    tops[k] = max(v, key=v.get)
            heard = (e.get("now") or {}).get("heard", "")
            print(f"{e['at']:7.2f} judge {e.get('purpose'):5} {e.get('ms')}ms tops={tops} heard={heard[:55]!r}")
        elif ev == "send" and e.get("type") in ("user", "decision", "line", "stop", "finish_line"):
            print(f"{e['at']:7.2f} send {e.get('type'):11} {e.get('action', '')} {e.get('text', '')[:55]!r}")
        elif ev == "respond":
            print(f"{e['at']:7.2f} respond {e.get('kind')}")
