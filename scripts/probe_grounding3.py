"""Debug grounding confirm with the real full-prompt state construction."""
import asyncio
import os

os.environ.setdefault("JEV_URL", "http://127.0.0.1:8099/v1/systemone")
os.environ.setdefault("LLM_BASE_URL", "http://127.0.0.1:8081/v1")
os.environ.setdefault("LLM_MODEL", "erina-llm")
os.environ.setdefault("LLM_API_KEY", "local")

import yaml  # noqa: E402

from rtchat_adapters.responder import CleanResponder, _clean_history  # noqa: E402

FULL = yaml.safe_load(open("profiles/erina.yaml", encoding="utf-8"))["prompt"]
MSGS = [
    {"role": "system", "content": FULL},
    {"role": "user", "content": "Hey!"},
    {"role": "assistant", "content": "Hello? It's me, Erina."},
    {"role": "user", "content": "Who won the latest Formula One race today?"},
]


async def main() -> None:
    r = CleanResponder()
    cleaned = _clean_history(list(MSGS))
    state = "\n".join(str(m.get("content", "")) for m in cleaned[-4:])[-900:]
    print("STATE TAIL>>>", state.replace("\n", " | ")[-500:])
    print("score:", await r._judge_needs_fact(state))


if __name__ == "__main__":
    asyncio.run(main())
