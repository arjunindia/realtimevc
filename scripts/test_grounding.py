"""Grounding test: factual question should trigger judge+lookup; greeting should not."""
import asyncio
import os

os.environ.setdefault("JEV_URL", "http://127.0.0.1:8099/v1/systemone")
os.environ.setdefault("LLM_BASE_URL", "http://127.0.0.1:8081/v1")
os.environ.setdefault("LLM_MODEL", "erina-llm")
os.environ.setdefault("LLM_API_KEY", "local")

from rtchat_adapters.responder import CleanResponder  # noqa: E402

SYSTEM = "You are Erina, a tsundere catgirl student. Short spoken replies only."


async def ask(text: str) -> None:
    r = CleanResponder()
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
    out = [line async for line in r.lines(msgs)]
    print(f"user: {text}\nerina: {' '.join(out)}\n", flush=True)


async def main() -> None:
    await ask("Who won the latest F1 race today?")
    await ask("Hey, how's your day going?")


if __name__ == "__main__":
    asyncio.run(main())
