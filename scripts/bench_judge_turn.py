"""Time Julia-1 on a real turn request from the last call log, at different state lengths."""
import asyncio
import glob
import json
import os
import time

if os.getenv("TORCH_THREADS"):
    import torch
    torch.set_num_threads(int(os.environ["TORCH_THREADS"]))

from rtchat_adapters.julia_judge import JuliaJudge, _question, state_text

entry = None
for log in sorted(glob.glob("runs/*.jsonl"), key=os.path.getmtime, reverse=True):
    for line in open(log, encoding="utf-8"):
        e = json.loads(line)
        if e.get("event") == "judge" and e.get("purpose") == "turn":
            entry = e
    if entry:
        break
if entry is None:
    raise SystemExit("no turn judge entry in runs/")

questions = {k: _question(k, q) for k, q in entry["questions"].items()}
questions = {k: q for k, q in questions.items() if q}
state = entry["state"]
print(f"{log}: {len(questions)} questions, state {len(state)} chars", flush=True)


async def main() -> None:
    judge = JuliaJudge()
    for limit in (len(state), 2500, 1500, 800):
        text = state_text(state, limit)
        t = time.perf_counter()
        await judge.ask(questions, text)
        print(f"  state<= {limit:5d} chars ({len(text):5d}): {time.perf_counter() - t:.3f} s", flush=True)
    # how one question alone costs, for comparison
    one = {"done": questions["done"]}
    t = time.perf_counter()
    await judge.ask(one, state_text(state, 1500))
    print(f"  1 question, state 1500: {time.perf_counter() - t:.3f} s", flush=True)


asyncio.run(main())
