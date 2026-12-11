"""Time Julia-1 on a realistic floor question, clipped as the adapter sends it."""
import asyncio
import time

from jev_interaction.judge.questions import floor, floor_criteria

from rtchat_adapters.julia_judge import JuliaJudge, _question

STATE = """Phone call between the user and Erina.
Who Erina is: Erina, a 20-year-old catgirl university student, chatting on a call like an ordinary friend. On the call: An ordinary student on the phone, not a performer. She lets a short pause stand before filling it.
Current pace of the call: normal.
Recent call:
user: hey I am Erina nice to meet you do you like Linkin Park
Erina: Oh! Linkin Park? My whole evening is basically them right now.
user: wait wait sorry I meant to ask about the Toreba thing

Erina is in the middle of saying: "Oh! Linkin Park? My whole evening is basically them right now."
Over it, for 1.4 s, the user is saying: "wait wait sorry I meant to ask about the Toreba thing"."""


async def main() -> None:
    judge = JuliaJudge()
    qs = {"floor": _question("floor", floor("Erina", floor_criteria(
        "Erina", finish=True, overrule=True, aside=True, jump=True)))}
    for i in range(6):
        t = time.perf_counter()
        out = await judge.ask(qs, STATE)
        took = time.perf_counter() - t
        ans = out.get("floor") or {}
        print(f"{i}: {took:.3f} s  choice={ans.get('choice')}  probs={ans.get('probabilities')}")


asyncio.run(main())
