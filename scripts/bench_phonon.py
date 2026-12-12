"""Phonon (xn-ptts Python wheel) bench: default voice + local clone from the
user's reference clip. Discovers the pyo3 API signatures empirically."""
import pathlib
import time

import numpy as np
import soundfile as sf

SR = 24000
OUT = pathlib.Path("voice-blends/phonon-test")
OUT.mkdir(parents=True, exist_ok=True)
TEXTS = [
    "Hey! I'm Erina. I was just listening to Linkin Park before class.",
    "Oh, stop it, you're going to make me blush. By the way, did you finish "
    "that essay for Professor Hartley? She said the deadline moved up to Friday.",
]
CLIP = "tools/kvoicewalk/target24.wav"


def median_f0(x: np.ndarray) -> float:
    frame, hop = 1024, 512
    vals = []
    for i in range(0, len(x) - frame, hop):
        f = x[i:i + frame] * np.hanning(frame)
        if np.sqrt(np.mean(f ** 2)) < 0.02:
            continue
        c = np.correlate(f, f, mode="full")[frame - 1:]
        lo, hi = int(SR / 400), int(SR / 80)
        lag = lo + int(np.argmax(c[lo:hi]))
        if c[lag] > 0.3 * c[0]:
            vals.append(SR / lag)
    return float(np.median(vals)) if vals else 0.0


def call_with_voice(fn, text, voice=None):
    """Try the plausible signature variants for synth/stream."""
    tries = []
    if voice:
        tries += [lambda: fn(text, voice), lambda: fn(text, voice=voice)]
    tries.append(lambda: fn(text))
    last = None
    for t in tries:
        try:
            return t()
        except TypeError as e:
            last = e
    raise last


def bench(tts, voice, tag):
    for ti, text in enumerate(TEXTS):
        for rep in range(2):
            t0 = time.perf_counter()
            x = np.asarray(call_with_voice(tts.synth, text, voice), dtype=np.float32)
            took = time.perf_counter() - t0
            dur = len(x) / SR
            sf.write(str(OUT / f"{tag}_{ti}_r{rep}.wav"), x, SR)
            print(f"synth {tag} t{ti} r{rep}: wall={took:.2f}s audio={dur:.2f}s "
                  f"RTF={took / dur:.3f} F0~{median_f0(x):.0f}Hz", flush=True)
        # stream: first chunk + total
        t0 = time.perf_counter()
        first = None
        n = 0
        stream = call_with_voice(tts.stream, text, voice)
        with stream as audio:
            for pcm in audio:
                if first is None:
                    first = time.perf_counter() - t0
                n += len(np.asarray(pcm))
        took = time.perf_counter() - t0
        print(f"stream {tag} t{ti}: first={first:.2f}s total={took:.2f}s audio={n / SR:.2f}s "
              f"RTF={took / (n / SR):.3f}", flush=True)


def main() -> None:
    import ptts

    print("devices:", ptts.available_devices(), "quants:", ptts.available_quants(),
          "threads:", ptts.get_num_threads(), flush=True)
    t0 = time.perf_counter()
    tts = ptts.TTS(lang="en")
    print(f"load: {time.perf_counter() - t0:.2f}s quant={tts.quant} device={tts.device} "
          f"sr={tts.sample_rate} prompt_sr={tts.voice_prompt_sample_rate} "
          f"clone={tts.supports_voice_cloning} voices={tts.voices}", flush=True)

    pcm, sr = sf.read(CLIP, dtype="float32")
    if pcm.ndim > 1:
        pcm = pcm.mean(axis=1)
    print(f"clip sr={sr} len={len(pcm)} prompt_sr={tts.voice_prompt_sample_rate}", flush=True)
    cloned = None
    for label, fn in [("clone(name,pcm)", lambda: tts.clone_voice("erina", pcm)),
                      ("clone(pcm)", lambda: tts.clone_voice(pcm))]:
        try:
            r = fn()
            print(f"{label} -> {type(r).__name__} {repr(r)[:160]}", flush=True)
            print("voices now:", tts.voices, flush=True)
            cloned = r
            break
        except Exception as e:  # noqa: BLE001
            print(f"{label} FAIL {type(e).__name__}: {e}", flush=True)
    if cloned is None and "erina" in list(tts.voices):
        cloned = "erina"

    bench(tts, None, "default")
    if cloned is not None:
        voice_arg = cloned if isinstance(cloned, str) else "erina"
        bench(tts, voice_arg, "clone")
    print("samples in", OUT)


if __name__ == "__main__":
    main()
