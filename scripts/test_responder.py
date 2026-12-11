"""CleanResponder end-to-end: the exact gen2 prompt from the last call, several samples."""
import asyncio
import pathlib

from jev_interaction import Profile
from jev_interaction.adapters import registry

SYSTEM = (pathlib.Path(registry.__file__).parent.parent / "prompts" / "system.md").read_text(encoding="utf-8")
SYSTEM = SYSTEM.format(name="Erina", profile=Profile.load("profiles/erina.yaml").prompt, speech="Speak plain spoken words only.")
MSGS = [
    {"role": "system", "content": SYSTEM},
    {"role": "user", "content": "[pace: normal \u00b7 event: the call was just picked up \u00b7 speak: English]"},
    {"role": "assistant", "content": "Hey! So I'm already at my desk. Did Linkin Park play on your playlist? I love those deep cuts \u2014 there's something about post-grunge that just hits different. Oh, and I was thinking about that Toreba prize too, you keep saying it's worth every penny but like...\u2014"},
    {"role": "user", "content": '(you were cut off there; they did not hear: "honestly, I\'m not sure I can afford all of it right now.")\n[pace: normal \u00b7 event: they said this and have now been silent for 10 s; it is not clear they had finished \u00b7 speak: English]\nHello'},
]


async def main() -> None:
    from rtchat_adapters.responder import CleanResponder
    r = CleanResponder()
    for i in range(4):
        lines = [line async for line in r.lines(MSGS, max_tokens=160)]
        print(f"sample {i}: {lines!r}", flush=True)


asyncio.run(main())
