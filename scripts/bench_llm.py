"""Bench the LLM on :8081 with Erina's real system prompt and call-style turns.

Usage: python scripts/bench_llm.py [label]   (server must be running on 8081)
"""
import json
import pathlib
import sys
import time

import httpx

LABEL = sys.argv[1] if len(sys.argv) > 1 else "llm"
URL = "http://127.0.0.1:8081/v1/chat/completions"

system_tpl = pathlib.Path(".venv/Lib/site-packages/jev_interaction/prompts/system.md").read_text(encoding="utf-8")
import yaml  # noqa: E402

profile = yaml.safe_load(pathlib.Path("profiles/erina.yaml").read_text(encoding="utf-8"))
SYSTEM = system_tpl.format(name="Erina", profile=profile["prompt"], speech=pathlib.Path(".venv/Lib/site-packages/jev_interaction/prompts/speech/plain.md").read_text(encoding="utf-8").strip())

DL = "[pace: normal \u00b7 event: {ev} \u00b7 speak: English]"
CASES = [
    ("pickup", [{"role": "user", "content": DL.format(ev="the call was just picked up")}]),
    ("toreba-win", [
        {"role": "user", "content": DL.format(ev="they spoke") + "\nHey Erina, I finally won that Toreba plushie!"},
    ]),
    ("stressed", [
        {"role": "assistant", "content": "Hey! How's your day going?"},
        {"role": "user", "content": DL.format(ev="they spoke") + "\nI'm feeling kind of stressed about my assignment, honestly."},
    ]),
    ("stop-talk", [
        {"role": "assistant", "content": "So anyway, the thing about crane games is that the timing on the claw is everything, and honestly once you learn the trick it stops being luck and becomes pure skill, right?"},
        {"role": "user", "content": DL.format(ev="they cut in while you were talking") + "\nstop, I want to talk about something else"},
    ]),
    ("linkin", [
        {"role": "user", "content": DL.format(ev="they spoke") + "\nDo you like Linkin Park?"},
    ]),
    ("backchannel-continue", [
        {"role": "assistant", "content": "I finally figured out why my bank balance keeps looking so scary every month."},
        {"role": "user", "content": DL.format(ev="it is still their turn and they will go on; a spot where you might let a small sound or a word slip in to show you are there, a few words at most, not an answer; or nothing") + "\nmm-hm"},
    ]),
]


def run() -> None:
    for name, history in CASES:
        msgs = [{"role": "system", "content": SYSTEM}, *history]
        for extra_label, extra in (("plain", {}), ("nothink", {"chat_template_kwargs": {"enable_thinking": False}})):
            body = {"model": "erina-llm", "messages": msgs, "max_tokens": 160, "temperature": 0.8, **extra}
            t = time.perf_counter()
            try:
                r = httpx.post(URL, json=body, timeout=120).json()
                took = time.perf_counter() - t
                msg = r["choices"][0]["message"]
                content = msg.get("content") or ""
                reasoning = msg.get("reasoning_content") or ""
                toks = r.get("usage", {}).get("completion_tokens", 0)
                print(f"[{LABEL}] {name} ({extra_label}, {took:.2f}s, {toks} tok): {content[:220]!r}", flush=True)
                if reasoning:
                    print(f"    REASONING: {reasoning[:160]!r}", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[{LABEL}] {name} ({extra_label}): ERROR {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    run()
