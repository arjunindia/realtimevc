"""Reproduce the gen2 'trailed' leak: cut-off history + trailed event, thinking off vs on."""
import json

import httpx

SYSTEM = open(r".venv\Lib\site-packages\jev_interaction\prompts\system.md", encoding="utf-8").read()
SYSTEM = SYSTEM.replace("{name}", "Erina").replace("{profile}", "You are Erina, a 20-year-old catgirl university student. Soft-hearted tsundere, friendly and shy.").replace("{speech}", "Speak plain spoken words only.")
MSGS = [
    {"role": "system", "content": SYSTEM},
    {"role": "user", "content": "[pace: normal \u00b7 event: the call was just picked up \u00b7 speak: English]"},
    {"role": "assistant", "content": "Hey! So I'm already at my desk. Did Linkin Park play on your playlist? I love those deep cuts \u2014 there's something about post-grunge that just hits different. Oh, and I was thinking about that Toreba prize too, you keep saying it's worth every penny but like...\u2014"},
    {"role": "user", "content": '(you were cut off there; they did not hear: "honestly, I\'m not sure I can afford all of it right now.")\n[pace: normal \u00b7 event: they said this and have now been silent for 10 s; it is not clear they had finished \u00b7 speak: English]\nHello'},
]


def run(label, extra):
    body = {"model": "erina-llm", "messages": MSGS, "stream": True, "max_tokens": 512, "temperature": 0.8, **extra}
    content, reasoning = "", ""
    with httpx.stream("POST", "http://127.0.0.1:8081/v1/chat/completions", json=body, timeout=90) as r:
        for raw in r.iter_lines():
            if not raw.startswith("data: ") or raw == "data: [DONE]":
                continue
            d = (json.loads(raw[6:]).get("choices") or [{}])[0].get("delta") or {}
            content += d.get("content") or ""
            reasoning += d.get("reasoning_content") or ""
    print(f"--- {label} ---")
    print("CONTENT:", repr(content[:400]))
    if reasoning:
        print("REASONING:", repr(reasoning[:200]))


for i in range(2):
    run(f"thinking OFF #{i}", {"chat_template_kwargs": {"enable_thinking": False}})
for i in range(2):
    run(f"thinking ON #{i}", {})
