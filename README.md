# rtchat

A fully local, full-duplex voice chat: Gemini/OpenAI-style callable-agent conversation with
zero API keys. Built on [Jev-Interaction](https://github.com/native-bond-lab/Jev-Interaction)
(server, session engine and browser page unchanged) with local adapters for every node.

## The stack

| node | model | where |
|---|---|---|
| speech recognition | [nemotron-speech-streaming-en-0.6b](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b) Q8 via [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp), cache-aware streaming | RTX 2050 (Vulkan) |
| turn-taking judge | [Julia-1](https://huggingface.co/SupersonicLabs/Julia-1) (144M decision model) | CPU |
| language model | [Model](https://huggingface.co/felipemarts/my-offline-girlfriend-1.7B-GGUF) Q4_K_M (LFM3 finetune) | RTX 2050 (CUDA) |
| speech synthesis | [nano-edge-tts](https://huggingface.co/drmhse/nano-edge-tts-standalone) (3.3M, Kokoro distillation) | CPU |

English only (ASR and TTS are English models). Persona: `profiles/erina.yaml`.

`parakeet-unified-en-0.6b` (buffered streaming) and `asr4all-l` (97M) are still registered
as alternative ASR providers (`ASR_PROVIDER=parakeet` with `PARAKEET_MODEL` pointing at the
unified GGUF, or `ASR_PROVIDER=asr4all`); Nemotron is the default because its cache-aware
streaming costs ~25 ms per 200 ms frame instead of re-encoding a 5.6 s window per chunk.

## Layout

```
rtchat_adapters/   the three local providers, registered via jev_interaction.adapters
profiles/          Erina, the persona (prompt for the LLM, manner for the judge)
scripts/           start_llm.ps1, run.ps1, smoke_call.py, bench_judge.py
models/            downloaded weights (not source)
vendor/llama.cpp/  llama-server (CUDA build)
.env               provider selection and model paths
```

## Setup (any OS)

Prerequisites: [uv](https://docs.astral.sh/uv/) and git. GPU optional (see tiers below).

```powershell
# Windows PowerShell
.\scripts\setup.ps1            # add -All for the optional ASR models
```

```sh
# Linux / macOS
./scripts/setup.sh             # add --all for the optional ASR models
```

That creates `.venv` from the locked dependencies (`uv.lock`), downloads the models
into `models/` (~3 GB core set), installs Julia editable, fetches a pinned prebuilt
llama.cpp into `vendor/llama.cpp`, installs the pinned transcribe.cpp wheels, and
writes `.env` from `.env.example`. Re-running is safe.

Then start two terminals:

```powershell
# 1. the language model (port 8081)          2. the call server and page (port 8080)
.\scripts\start_llm.ps1                      .\scripts\run.ps1
```
```sh
./scripts/start_llm.sh                       ./scripts/run.sh
```

Open http://localhost:8080, pick **Erina** and click the orb. Allow the microphone.
Headphones strongly recommended: without them the speaker echo confuses barge-in detection.

### Hardware tiers

| tier | what changes |
|---|---|
| Any machine (baseline) | Locked deps install the CPU torch wheel; LLM/ASR still use their native GPU/CPU paths as available below. |
| CPU-only / small GPU | Start the LLM with `LLAMA_NGL=0` (e.g. `$env:LLAMA_NGL='0'; .\scripts\start_llm.ps1`). Everything else already runs on CPU; expect slower replies. |
| NVIDIA GPU ≥4 GB VRAM (tested: RTX 2050) | Defaults as-is: LLM fully offloaded, streaming ASR on Vulkan/CUDA via transcribe.cpp wheels. |
| Bigger GPU | Same setup; consider raising `-c` context or swapping the LLM GGUF in `scripts/start_llm.*` (any OpenAI-compatible model works via `.env`). |

A headless call (send a WAV as the microphone, print the replies):
`.venv\Scripts\python.exe scripts\smoke_call.py sample.wav` (Windows) /
`.venv/bin/python scripts/smoke_call.py sample.wav` (POSIX).

## Changing things

- **Voice:** `NANO_TTS_VOICE` in `.env` or `voices.nano` in the persona (Kokoro voices:
  `af_*`/`am_*` American, `bf_*`/`bm_*` British; `af_heart`, `af_bella`, `af_nicole` are good starts).
- **Language model:** any OpenAI-compatible server. Change `-m`/`-a` in `scripts/start_llm.ps1`
  and `LLM_MODEL` in `.env`. A bigger model (e.g. MiniCPM5-15B Q4) also works if you accept
  much slower replies on this hardware.
- **Persona:** edit `profiles/erina.yaml`; `prompt` is what the LLM reads, `manner` what the
  turn-taking judge reads.

## Desktop / portable app

`desktop/app.py` runs the same stack in a native window (pywebview/WebView2)
instead of a browser tab. On first launch it downloads everything the preset
needs (LLM, Julia judge, Cohere ASR, nano-tts, llama.cpp, Raven runtime) with
an in-window progress page, writes the preset `.env`, then boots the servers
and loads the normal UI. From source:

```powershell
uv run python desktop/app.py   # or .venv\Scripts\python.exe desktop\app.py
```

For a distributable build, `portable/build.ps1` freezes it with PyInstaller
(`--windowed`, onedir) and zips `dist\ErinaRTChat\` — extract anywhere
writable; models download next to the exe on first launch. Windows 10 may
need the Microsoft Edge WebView2 runtime installed.

## Known limits

- English only.
- The judge (Julia-1, CPU) takes ~3–4 s for the engine's full turn request (a dozen
  questions over the call state). The turn is therefore decided by the SmartTurn sound
  model when it is confident (`JEV_SOUND_RULE=or`), so the reply is not held back; the
  judge's answer lands in the background. The first decision after server start also
  waits for the model to load (~20 s, warmed in the background at startup).
- Parakeet/Nemotron runs through Vulkan: transcribe.cpp 0.6.0's CUDA streaming path
  returns blank text for parakeet-unified; Vulkan is correct for both. The model is
  warmed at server start; a call in the first seconds may still wait for it.
- Speaker echo: the browser's echo cancellation plus the recognizer's fuzzy echo
  suppression (segments matching the agent's just-spoken lines are dropped) handle most
  of it, but headphones are still a large quality win, especially for barge-in.
- The 1.7B model is small: replies are short and occasionally drift or reason out loud
  about the conversation ("Okay, so the user just said..."). The responder
  (`rtchat_adapters/responder.py`) forces thinking off, strips think spans, and drops
  such meta lines before they reach TTS, but it cannot fix every incoherent line.
- jevos (feder-cr/jev) is installed in `vendor/jev` but not used: on this CPU it needs
  ~15 s for the engine's turn request, several times Julia.
- The long-term memory tools the model was trained on (`memory_search`, `memory_save`, ...)
  are v2: v1 has no memory between calls. (Eunoia 1.7B was also benched as an alternative LLM.)
