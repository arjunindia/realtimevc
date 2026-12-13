"""Debug grounding confirm: exact responder state + raw judge response."""
import asyncio
import os

os.environ.setdefault("JEV_URL", "http://127.0.0.1:8099/v1/systemone")
os.environ.setdefault("LLM_BASE_URL", "http://127.0.0.1:8081/v1")
os.environ.setdefault("LLM_MODEL", "erina-llm")
os.environ.setdefault("LLM_API_KEY", "local")

import httpx  # noqa: E402

from rtchat_adapters.responder import CleanResponder, _clean_history  # noqa: E402

SYSTEM = "You are Erina, a tsundere catgirl student. Short spoken replies only."
USER = "Who won the latest F1 race today?"


async def main() -> None:
    r = CleanResponder()
    print("judge_url:", r.judge_url)
    cleaned = _clean_history([{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER}])
    state = "\n".join(str(m.get("content", "")) for m in cleaned[-4:])[-900:]
    print("STATE>>>", state.replace("\n", " | ")[:400])
    print("needs_fact:", await r._judge_needs_fact(state))
    raw = await httpx.AsyncClient(timeout=30).post(
        r.judge_url, headers={"Authorization": "Bearer local"},
        json={"model": "judge", "state": state, "questions": {"need_fact": {
            "type": "noul", "instructions":
            "Is this question about something that happened very recently or is true only "
            "right now, such that the answer cannot be known from general training knowledge?"}}})
    print(raw.status_code, raw.text[:300])


if __name__ == "__main__":
    asyncio.run(main())
