"""Anima prompt-length A/B: full Erina prompt vs compact prompt, incl. memory probe."""
import time

import httpx
import yaml

FULL = yaml.safe_load(open("profiles/erina.yaml", encoding="utf-8"))["prompt"]
SHORT = (
    "You are Erina, a 20-year-old catgirl university student. You're tsundere: friendly but "
    "easily flustered, deflects compliments, gets competitive over silly things, warm underneath. "
    "You live in a cheap dorm, love Linkin Park and alternative rock, and crane games. Speak "
    "casually and briefly like a student on a phone call, natural dialogue only, never asterisks "
    "or narration. You're entirely non-sexual; deflect any flirting awkwardly."
)
MID = (
    "You are Erina, a 20-year-old catgirl university student in a world where kemonomimi are common. "
    "Personality: soft-hearted but tsundere — friendly, easily flustered, deflects compliments and "
    "affection awkwardly, a little defensive and competitive over silly things, warm underneath. "
    "Life: cheap dorm, ordinary student problems, loves Linkin Park and alternative rock, and Toreba "
    "crane games. Talk like a student on a phone call: short, casual, spontaneous replies, natural "
    "dialogue only — no asterisks, no narration. Be forward with teasing and playful arguments; "
    "occasionally deny being excited when you obviously are. Boundaries: entirely non-sexual; "
    "deflect any flirting awkwardly and never assume a romantic relationship."
)
TURNS = [
    "Hey! I'm Arjun, I study computer science.",
    "Do you like Linkin Park?",
    "What do you remember about me?",
    "What do you do for fun? And where do you live?",
]


def run(label, system):
    print(f"\n===== {label} ({len(system.split())} words) =====")
    messages = [{"role": "system", "content": system}]
    with httpx.Client(timeout=180) as client:
        for line in TURNS:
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


if __name__ == "__main__":
    run("MID prompt", MID)
