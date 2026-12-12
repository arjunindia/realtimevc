"""Phonon catalog voices via downloaded .safetensors + add_voice; q8 timing."""
import pathlib
import time

import numpy as np
import soundfile as sf

import ptts

OUT = pathlib.Path("voice-blends/phonon-test")
TEXT = "Hey! I'm Erina. I was just listening to Linkin Park before class."
CATALOG = [("Zoey", "NbpkqMVS3CJeq2j8"), ("Juniper", "NIWIOv5vTi5eRMj8")]


def synth_with(tts, text, voice):
    """Try the plausible synth/stream voice kwarg spellings."""
    attempts = []
    if voice:
        attempts += [lambda: tts.synth(text, voice=voice),
                     lambda: tts.synth(text, voice_name=voice)]
    attempts.append(lambda: tts.synth(text))
    last = None
    for a in attempts:
        try:
            return a()
        except TypeError as e:
            last = e
    raise last


def main() -> None:
    tts = ptts.TTS(lang="en", quant="q8_0")
    print(f"quant={tts.quant} voices={tts.voices}", flush=True)
    # default voice q8 timing (2 reps)
    for rep in range(2):
        t0 = time.perf_counter()
        x = np.asarray(synth_with(tts, TEXT, None), dtype=np.float32)
        took = time.perf_counter() - t0
        print(f"default q8 r{rep}: wall={took:.2f}s audio={len(x) / 24000:.2f}s "
              f"RTF={took / (len(x) / 24000):.3f}", flush=True)
    # catalog voices from downloaded safetensors files under voices/
    for name, vid in CATALOG:
        path = pathlib.Path("voices") / f"phonon-{vid}.safetensors"
        if not path.is_file():
            print(f"{name}: missing {path}, skipping", flush=True)
            continue
        for label, fn in [(f"add_voice({name!r}, path)", lambda p=path, n=name: tts.add_voice(n, str(p))),
                          (f"add_voice(path)", lambda p=path: tts.add_voice(str(p)))]:
            try:
                r = fn()
                print(f"{label} -> {repr(r)[:120]} voices={tts.voices}", flush=True)
                break
            except Exception as e:  # noqa: BLE001
                print(f"{label} FAIL {type(e).__name__}: {str(e)[:220]}", flush=True)
        if name not in list(tts.voices):
            continue
        t0 = time.perf_counter()
        x = np.asarray(synth_with(tts, TEXT, name), dtype=np.float32)
        took = time.perf_counter() - t0
        p = OUT / f"catalog-{name}.wav"
        sf.write(str(p), x, 24000)
        print(f"voice={name} wall={took:.2f}s audio={len(x) / 24000:.2f}s "
              f"RTF={took / (len(x) / 24000):.3f} -> {p}", flush=True)


if __name__ == "__main__":
    main()
