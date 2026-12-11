import glob
import json
import os

f = max(glob.glob("runs/*.jsonl"), key=os.path.getmtime)
print(f)
for line in open(f, encoding="utf-8"):
    e = json.loads(line)
    if e.get("event") == "end":
        for t in e.get("ledger", []):
            print(f"{t.get('role')} over={t.get('over')} cut={t.get('cut')} text={t.get('text', '')[:70]!r}")
