"""Persona sample against the swapped-in MiniCPM5-2B server on :8081."""
import time

import httpx
import yaml

profile = yaml.safe_load(open("profiles/erina.yaml", encoding="utf-8"))
messages = [{"role": "system", "content": profile["prompt"]}]
turns = [
    "Hey!",
    "Do you like Linkin Park?",
    "You're just saying that to be nice, aren't you?",
]
with httpx.Client(timeout=180) as client:
    for line in turns:
        messages.append({"role": "user", "content": line})
        t0 = time.perf_counter()
        r = client.post("http://127.0.0.1:8081/v1/chat/completions", json={
            "model": "erina-llm", "messages": messages, "max_tokens": 160,
            "temperature": 0.8, "chat_template_kwargs": {"enable_thinking": False},
        })
        took = time.perf_counter() - t0
        reply = r.json()["choices"][0]["message"]["content"].strip()
        print(f"[{took:.2f}s] user: {line}\n         erina: {reply}", flush=True)
        messages.append({"role": "assistant", "content": reply})
