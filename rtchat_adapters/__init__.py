"""Local providers for Jev-Interaction: Parakeet/asr4all (ASR), Julia-1 (judge), nano-edge-tts (TTS).

Registered through the entry point group `jev_interaction.adapters`, so the upstream server,
session engine and page run unchanged:

    ASR_PROVIDER=parakeet   TTS_PROVIDER=nano   (the judge replaces the built-in `jev` provider)
"""
from __future__ import annotations

import os
import threading
from pathlib import Path


def _paces():
    """Upstream paces with a lower yield bar: on this CPU/Julia the default 0.5 yield
    threshold rarely fires, so interruptions felt impossible."""
    from jev_interaction.config import DEFAULT_PACES, Pace
    lower = {"normal": 0.25, "patient": 0.2}
    return [Pace(p.name, p.description, max_wait_ms=p.max_wait_ms,
                 yield_p=lower.get(p.name, p.yield_p), leads=p.leads,
                 lead_after_s=p.lead_after_s, cut_in=p.cut_in) for p in DEFAULT_PACES]


def register(registry) -> None:
    from .julia_judge import make_judge
    from .nano_tts import make_tts
    from .parakeet import make_parakeet, warm as parakeet_warm

    # A preset of the upstream timings with a longer judge timeout, for a slower local judge.
    from jev_interaction import presets
    presets.PRESETS.setdefault("rtchat", {**presets.PRESETS["recommended"], "judge_timeout_s": 30.0,
                                          "paces": _paces()})

    # Load the models in the background at startup, staggered: three heavy loads at
    # once starve the first call (and each other) on this CPU.
    import time as _time
    def _later(fn, delay, name):
        def run():
            _time.sleep(delay)
            fn()
        threading.Thread(target=run, daemon=True, name=name).start()
    _warm_path = {"moonshine-medium": "models/moonshine-streaming-medium/moonshine-streaming-medium-Q8_0.gguf",
                  "moonshine-small": "models/moonshine-streaming-small/moonshine-streaming-small-Q8_0.gguf",
                  "nemotron": "models/nemotron-streaming/nemotron-speech-streaming-en-0.6b-Q8_0.gguf"}.get(
        (os.getenv("ASR_PROVIDER") or "").lower(),
        os.getenv("PARAKEET_MODEL", "models/nemotron-streaming/nemotron-speech-streaming-en-0.6b-Q8_0.gguf"))
    parakeet_warm(Path(_warm_path), "Vulkan0")
    if not (os.getenv("JEV_URL") or "").strip():  # JEV_URL set -> HTTP judge (llama.cpp decision model)
        _later(make_judge().warm, 8, "julia-warm")
    _later(lambda: make_tts()._render("Ready."), 20, "tts-warm")
    if (os.getenv("TTS_PROVIDER") or "").lower() == "raven":
        from .raven_tts import make_raven_tts
        _later(lambda: make_raven_tts()._render("Ready."), 20, "raven-warm")
    if (os.getenv("TTS_PROVIDER") or "").lower() == "phonon":
        from .phonon_tts import make_phonon_tts
        _later(lambda: make_phonon_tts()._render("Ready."), 20, "phonon-warm")

    try:  # optional ASR: needs torch+transformers (absent in the slim portable build)
        from .asr4all import make_asr

        registry.register("asr", "asr4all", make_asr, [
            registry.Setting("ASR4ALL_MODEL", "Model folder", default="models/asr4all-l"),
            registry.Setting("ASR4ALL_COMMIT_CHUNK", "Commit chunk (frames @25 Hz)", default="16"),
            registry.Setting("ASR4ALL_RIGHT_CTX", "Right context (frames)", default="4"),
        ], label="asr4all-l (local)")
    except ImportError:
        pass

    registry.register("asr", "parakeet", make_parakeet, [
        registry.Setting("PARAKEET_MODEL", "Model file", default="models/nemotron-streaming/nemotron-speech-streaming-en-0.6b-Q8_0.gguf"),
        registry.Setting("PARAKEET_ATT_RIGHT", "Cache-aware right context frames (6 = 480 ms)", default="6"),
        registry.Setting("PARAKEET_LEFT_MS", "Buffered left context (ms)", default="5600"),
        registry.Setting("PARAKEET_CHUNK_MS", "Buffered chunk (ms)", default="160"),
        registry.Setting("PARAKEET_RIGHT_MS", "Buffered right context / lookahead (ms)", default="160"),
    ], label="Nemotron Streaming 0.6B (local)")

    # The same recognizer with fixed model files, so the settings page can pick between
    # them (ASR_PROVIDER=moonshine-medium | moonshine-small | nemotron | parakeet).
    from .parakeet import ParakeetRecognizer

    def _fixed(path):
        return lambda language="en", **_: ParakeetRecognizer(language=language, model=path)

    registry.register("asr", "nemotron", _fixed("models/nemotron-streaming/nemotron-speech-streaming-en-0.6b-Q8_0.gguf"),
                      label="Nemotron Speech Streaming 0.6B (local)")
    registry.register("asr", "moonshine-medium", _fixed("models/moonshine-streaming-medium/moonshine-streaming-medium-Q8_0.gguf"),
                      label="Moonshine Streaming Medium (local)")
    registry.register("asr", "moonshine-small", _fixed("models/moonshine-streaming-small/moonshine-streaming-small-Q8_0.gguf"),
                      label="Moonshine Streaming Small (local)")

    from .whistle import make_whistle, warm as whistle_warm
    registry.register("asr", "whistle", make_whistle, [
        registry.Setting("WHISTLE_SILENCE_MS", "Segment close pause (ms)", default="500"),
        registry.Setting("WHISTLE_KEYWORDS", "Keyword bias (comma separated)", default="Erina,Toreba,Linkin Park"),
    ], label="Whistle 16.9MB (local, segment ASR)")
    _later(whistle_warm, 2, "whistle-warm")

    from .cohere import make_cohere, warm as cohere_warm
    registry.register("asr", "cohere", make_cohere, [
        registry.Setting("COHERE_MODEL", "Model file", default="models/cohere-nano/cohere-transcribe-2.0-nano-Q8_0.gguf"),
        registry.Setting("COHERE_STYLE", "Transcript style: verbatim | clean", default="verbatim"),
        registry.Setting("COHERE_SILENCE_MS", "Segment close pause (ms)", default="500"),
    ], label="Cohere Transcribe 2.0 Nano (local, segment ASR)")
    _later(cohere_warm, 4, "cohere-warm")

    registry.register("tts", "nano", make_tts, [
        registry.Setting("NANO_TTS_MODEL", "Model folder", default="models/nano-edge-tts"),
        registry.Setting("NANO_TTS_VOICE", "Voice", default="af_heart", hint="af_* / am_* / bf_* / bm_* or a custom pack name"),
        registry.Setting("NANO_PITCH_UP", "Pitch shift (x)", default="1.0", hint="1.15 = higher pitch, faster too; pair with speed below"),
        registry.Setting("NANO_PITCH_MODE", "Pitch method: resample | psola", default="resample"),
        registry.Setting("NANO_TTS_SPEED", "Speed", default="1.0"),
    ], label="nano-edge-tts (local)", speech=lambda: "plain")

    from .phonon_tts import make_phonon_tts
    registry.register("tts", "phonon", make_phonon_tts, [
        registry.Setting("PHONON_VOICE", "Voice", default="default",
                         hint="default, a catalog voice name, or a stem in voices/ (e.g. phonon-clone)"),
        registry.Setting("PHONON_QUANT", "Quantization", default="q8_0"),
        registry.Setting("PHONON_PITCH", "Pitch shift (x)", default="1.0", hint="PSOLA shift; 0.85 = lower, 1.15 = higher"),
        registry.Setting("PHONON_LANG", "Language", default="en"),
    ], label="Phonon (local, xn-ptts)", speech=lambda: "plain")

    from .raven_tts import make_raven_tts
    registry.register("tts", "raven", make_raven_tts, [
        registry.Setting("RAVEN_VOICE", "Clone voice", default="erina", required=True,
                         hint="Name in voices/ (e.g. erina) or a wav/mp3 path; applies to the next line"),
        registry.Setting("RAVEN_TEMPERATURE", "Temperature", default="0.7"),
        registry.Setting("RAVEN_LSD_STEPS", "LSD steps", default="1"),
        registry.Setting("RAVEN_BROWSER", "Synthesize in browser (WASM)", default="0",
                         hint="1 = browser PocketTTS WASM engine instead of server; slower on this CPU, opt-in"),
    ], label="PocketTTS-RAVEN clone (local)", speech=lambda: "plain")

    # The language model, through a responder that forces thinking off and keeps
    # reasoning out of the spoken lines (see responder.py). Replaces the built-in
    # openai-compatible provider, whose 400-fallback drops the thinking switch.
    from .responder import make_clean_responder
    registry.register("llm", "openai-compatible", make_clean_responder, [
        registry.Setting("LLM_BASE_URL", "Endpoint (OpenAI-compatible)", "接口地址（兼容 OpenAI）", required=True),
        registry.Setting("LLM_API_KEY", "API key", "密钥", secret=True),
        registry.Setting("LLM_MODEL", "Model", "模型", required=True),
        registry.Setting("LLM_TEMPERATURE", "Temperature", "温度", default="0.8")], label="OpenAI-compatible (clean)")

    # The judge node has a single built-in provider named "jev"; replacing it keeps the
    # engine's default wiring (no JUDGE_PROVIDER setting exists) while running Julia-1 locally.
    if not (os.getenv("JEV_URL") or "").strip():  # else upstream's built-in JevClient (HTTP /v1/systemone)
        registry.register("judge", "jev", make_judge, [
            registry.Setting("JULIA_MODEL", "Model folder", default="models/Julia-1"),
            registry.Setting("JULIA_CPU_THREADS", "CPU threads", default="8"),
        ], label="Julia-1 (local)")
