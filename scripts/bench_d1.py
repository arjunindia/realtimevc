"""Bench d1-omni-600M on floor decisions: audio mode vs text mode, latency + accuracy."""
import json
import pathlib
import time

import numpy as np
import soundfile as sf
import torch
from transformers import AutoModel

MODEL = "models/d1-omni-600M"
CLIPS = pathlib.Path("bench-clips")
AGENT_LINE = "I was just finishing up an assignment and realized I needed a coffee before class."

REAL_NO = ("they want what is happening to end: they tell the agent to stop, quit or leave them alone, or say they do not "
           "want this; anger, swearing, arguing, refusing a request or venting are the user still in the conversation")
NAME = "Erina"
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


def state_for(text: str | None) -> str:
    base = (f"Phone call between the user and {NAME}.\n"
            f"{NAME} is in the middle of saying: \"{AGENT_LINE}\"\n")
    if text:
        return base + f"Over it, for 1.2 s, the user is saying: \"{text}\"."
    return base + "The user is speaking over her."


def main() -> None:
    torch.set_num_threads(8)
    t0 = time.perf_counter()
    model = AutoModel.from_pretrained(MODEL, trust_remote_code=True, dtype=torch.float32).to("cpu").eval()
    print(f"loaded in {time.perf_counter() - t0:.1f}s", flush=True)
    cases = json.loads((CLIPS / "cases.json").read_text(encoding="utf-8"))
    cases.append({"id": "silence", "text": "", "expect": "carry_on", "file": None})

    for idx, case in enumerate(cases):
        path = CLIPS / case["file"] if case["file"] else None
        audio = None
        if path:
            audio, sr = sf.read(str(path), dtype="int16")
        else:
            audio = np.zeros(32000, dtype=np.int16)

        row = [case["id"], f"expect={case['expect']}"]
        for mode in ("audio", "text"):
            try:
                t = time.perf_counter()
                if mode == "audio":
                    out = model.system_one(state_for(None), QUESTIONS, audio=audio)
                else:
                    out = model.system_one(state_for(case["text"]), QUESTIONS)
                took = time.perf_counter() - t
                ans = out["answers"]["floor"]
                probs = ans.get("probabilities", {})
                top = ans.get("choice")
                ptxt = ",".join(f"{k}:{v:.2f}" for k, v in sorted(probs.items(), key=lambda kv: -kv[1]))
                row.append(f"{mode}: {top} ({took:.2f}s) [{ptxt}]")
            except Exception as exc:  # noqa: BLE001
                row.append(f"{mode}: ERROR {type(exc).__name__}: {exc}")
        print(" | ".join(row), flush=True)


if __name__ == "__main__":
    main()
