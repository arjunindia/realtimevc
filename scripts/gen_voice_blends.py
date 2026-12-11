"""Blend Kokoro voicepacks into candidate custom voices and render test lines."""
import pathlib
import sys

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, "models/nano-edge-tts")
from nano_tts import load  # noqa: E402

OUT = pathlib.Path("voice-blends")
OUT.mkdir(exist_ok=True)
LINES = [
    "Hey! I'm Erina. I was just listening to Linkin Park before class.",
    "Oh, stop it, you're going to make me blush. I was not practicing that Toreba claw trick for hours, okay?",
]


def main() -> None:
    tts = load(folder="models/nano-edge-tts", device="cpu")
    packs = {n: tts.voice(n) for n in ("af_heart", "af_bella", "af_sky", "af_nicole")}
    for n, p in packs.items():
        print(n, tuple(p.shape), p.dtype, flush=True)
    rows = min(p.shape[0] for p in packs.values())

    def blend(weights: dict[str, float]) -> torch.Tensor:
        out = sum(w * packs[n][:rows].float() for n, w in weights.items())
        return out.to(next(iter(packs.values())).dtype)

    candidates = {
        "af_blend_hb": {"af_heart": 0.5, "af_bella": 0.5},
        "af_blend_bs": {"af_bella": 0.6, "af_sky": 0.4},
        "af_blend_hbn": {"af_heart": 0.5, "af_bella": 0.25, "af_nicole": 0.25},
        "af_blend_extrap": {"af_heart": 1.3, "af_bella": -0.3},
    }
    for name, weights in candidates.items():
        tts._voices[name] = blend(weights)
        for i, line in enumerate(LINES):
            audio = tts(line, voice=name)
            path = OUT / f"{name}_{i}.wav"
            sf.write(str(path), np.asarray(audio, dtype=np.float32), 24000)
        print("wrote", name, flush=True)
    # save the blend packs so the adapter can load the winner later
    for name in candidates:
        torch.save(tts._voices[name], OUT / f"{name}.pt")
    print("packs saved alongside wavs")


if __name__ == "__main__":
    main()
