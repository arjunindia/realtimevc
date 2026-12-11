"""Julia-1 (text) on the same floor cases as bench_d1.py, for comparison."""
import asyncio
import json
import pathlib
import time

from rtchat_adapters.julia_judge import JuliaJudge

AGENT_LINE = "I was just finishing up an assignment and realized I needed a coffee before class."
NAME = "Erina"
REAL_NO = ("they want what is happening to end: they tell the agent to stop, quit or leave them alone, or say they do not "
           "want this; anger, swearing, arguing, refusing a request or venting are the user still in the conversation")
QUESTIONS = {"floor": {"type": "choice",
                       "instructions": f"Both are talking at once. What is the user doing, and what does {NAME} do?",
                       "criteria": {
                           "carry_on": f"the user is reacting, agreeing, laughing or playing along with {NAME}; {NAME} carries on",
                           "yield": (f"the user needs the floor now: asking {NAME} to stop or wait ({REAL_NO}), bringing a "
                                     f"question or a remark of their own, or a change of subject; {NAME} stops mid-sentence and listens"),
                           "finish_first": (f"the user is fine with {NAME} finishing the sentence it is on before they are answered "
                                            f"('go on', 'finish that', 'say the rest'): {NAME} finishes it, then answers"),
                           "jump_in": (f"what they broke in with lights {NAME} up and cannot wait: a thing they turn out to share, "
                                       f"news, a laugh at the same time; {NAME} drops the line and reacts at once in a few excited words"),
                       }}}


async def main() -> None:
    judge = JuliaJudge()
    cases = json.loads(pathlib.Path("bench-clips/cases.json").read_text(encoding="utf-8"))
    cases.append({"id": "silence", "text": "", "expect": "carry_on"})
    for case in cases:
        state = (f"Phone call between the user and {NAME}.\n"
                 f"{NAME} is in the middle of saying: \"{AGENT_LINE}\"\n"
                 f"Over it, for 1.2 s, the user is saying: \"{case['text']}\".")
        t = time.perf_counter()
        out = await judge.ask(QUESTIONS, state)
        took = time.perf_counter() - t
        ans = out.get("floor") or {}
        probs = ans.get("probabilities") or {}
        ptxt = ",".join(f"{k}:{v:.2f}" for k, v in sorted(probs.items(), key=lambda kv: -kv[1]))
        print(f"{case['id']:16} expect={case['expect']:10} -> {ans.get('choice')} ({took:.2f}s) [{ptxt}]", flush=True)


asyncio.run(main())
