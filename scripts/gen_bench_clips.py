"""Generate floor-test clips with nano-edge-tts: stop/yield cases vs backchannel cases.

Each clip: bench-clips/<case>.wav (16 kHz int16 mono for d1) + cases.json with text + expected floor choice.
"""
import json
import pathlib
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, "models/nano-edge-tts")
from nano_tts import load  # noqa: E402

OUT = pathlib.Path("bench-clips")
OUT.mkdir(exist_ok=True)

# (id, text, expected top choice, voice, speed)
CASES = [
    ("stop_calm", "Stop, let me talk.", "yield", "af_heart", 1.0),
    ("stop_sharp", "No no, stop! Hold on, let me finish.", "yield", "af_heart", 1.15),
    ("wanttalk", "Wait, I want to talk about something else.", "yield", "af_heart", 1.0),
    ("hey_stop", "Hey, stop interrupting me for a second.", "yield", "am_michael", 1.1),
    ("question_over", "Wait, what do you mean by that?", "yield", "af_heart", 1.05),
    ("backchannel_mm", "Mm-hm.", "carry_on", "af_heart", 1.0),
    ("backchannel_yeah", "Yeah, go on.", "carry_on", "af_heart", 1.0),
    ("backchannel_uhhuh", "Uh-huh, I see.", "carry_on", "am_michael", 1.0),
    ("thanks", "Thank you.", "carry_on", "af_heart", 1.0),
    ("laugh", "Oh wow, really?", "jump_in", "af_heart", 1.1),
]


def to16k_int16(audio24k: np.ndarray) -> np.ndarray:
    n = int(len(audio24k) * 16000 / 24000)
    x = np.interp(np.arange(n) * (24000 / 16000), np.arange(len(audio24k)), audio24k).astype(np.float32)
    return (np.clip(x, -1, 1) * 32767).astype(np.int16)


def main() -> None:
    tts = load(folder="models/nano-edge-tts", device="cpu")
    manifest = []
    for cid, text, expect, voice, speed in CASES:
        audio = tts(text, voice=voice, speed=speed)
        pcm = to16k_int16(np.asarray(audio, dtype=np.float32))
        path = OUT / f"{cid}.wav"
        sf.write(str(path), pcm, 16000, subtype="PCM_16")
        manifest.append({"id": cid, "text": text, "expect": expect, "file": f"{cid}.wav", "seconds": round(len(pcm) / 16000, 2)})
        print(cid, manifest[-1]["seconds"], "s", flush=True)
    (OUT / "cases.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print("wrote", len(manifest), "clips")


if __name__ == "__main__":
    main()
