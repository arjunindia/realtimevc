# rtchat

A fully local, full-duplex voice chat: Gemini/OpenAI-style callable-agent conversation with
zero API keys. Built on [Jev-Interaction](https://github.com/native-bond-lab/Jev-Interaction)
(server, session engine and browser page unchanged) with local adapters for every node.

## Screenshots

| Idle | Listening — the judge chip shows its live decision |
|---|---|
| ![Erina idle screen with the call orb](docs/screenshots/01-idle.png) | ![Listening state with a carry_on decision chip and live captions](docs/screenshots/02-listening.png) |

![Speaking state with live captions](docs/screenshots/03-speaking.png)

<sub>Speaking, with live captions. The window is the frameless desktop app; the same UI runs in a browser tab.</sub>

## The stack

| node | model | where |
|---|---|---|
| speech recognition | [Cohere Transcribe 2.0 Nano](https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf) Q8 via [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) (segment ASR; Nemotron streaming alternative) | RTX 2050 (Vulkan) |
| turn-taking judge | [Julia-1 GGUF](https://huggingface.co/ggml-org/Julia-1-GGUF) decision model via llama.cpp `/v1/systemone` (in-process torch Julia-1 alternative) | RTX 2050 / CPU |
| language model | [my-offline-girlfriend-1.7B](https://huggingface.co/felipemarts/my-offline-girlfriend-1.7B-GGUF) Q4_K_M (LFM3 finetune) | RTX 2050 (CUDA) |
| speech synthesis | [Phonon 31m](https://huggingface.co/gradium/phonon-31m-en) ([xn-ptts](https://github.com/gradium-ai/xn-ptts) Rust runtime; cloned Studio voice by default, nano-edge-tts alternative) | CPU |

English only (ASR and TTS are English models). Persona: `profiles/erina.yaml`.

Cohere is the default ASR (most accurate in our tests); Nemotron streaming
(`ASR_PROVIDER=nemotron`), `parakeet-unified-en-0.6b`, Moonshine and `asr4all-l` remain
registered alternatives. The judge defaults to the GGUF decision server
(`JEV_URL=http://127.0.0.1:8099/v1/systemone`); unset it to fall back to the in-process
torch Julia-1. TTS defaults to Phonon; `TTS_PROVIDER=nano` selects nano-edge-tts
(Kokoro voices, `voices.nano` in the persona, custom voicepacks in `voice-blends/`).

## Layout

```
rtchat_adapters/   local providers (ASR/TTS/judge/LLM), registered via jev_interaction.adapters
desktop/           portable app launcher (window + first-run downloads)
profiles/          Erina, the persona (prompt for the LLM, manner for the judge)
scripts/           start_llm.ps1, start_judge.ps1, run.ps1, smoke_call.py, bench_*.py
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

- **Voice:** Phonon by default (`PHONON_VOICE` in `.env` or `voices.phonon` in the
  persona — a checkpoint/catalog voice name, or a `.safetensors` stem in `voices/`,
  e.g. cloned in Gradium Studio). Switch with `TTS_PROVIDER=nano` for nano-edge-tts
  (`NANO_TTS_VOICE`, Kokoro `af_*`/`am_*`/`bf_*`/`bm_*`; `af_heart`, `af_bella`, `af_nicole`
  are good starts), or `TTS_PROVIDER=raven` for the PocketTTS-RAVEN clone runtime.
- **Language model:** any OpenAI-compatible server. Change `-m`/`-a` in `scripts/start_llm.ps1`
  and `LLM_MODEL` in `.env`. A bigger model (e.g. MiniCPM5-15B Q4) also works if you accept
  much slower replies on this hardware.
- **Persona:** edit `profiles/erina.yaml`; `prompt` is what the LLM reads, `manner` what the
  turn-taking judge reads.

## Desktop / portable app

`desktop/app.py` runs the same stack in a native frameless window (pywebview;
custom titlebar with minimize/maximize/close) instead of a browser tab. On
first launch it downloads everything the preset needs (LLM, Julia GGUF judge,
Cohere ASR, Phonon/nano-tts, llama.cpp, Raven runtime) with an in-window
progress page, writes the preset `.env`, autostarts the LLM and judge servers,
then loads the normal UI. From source:

```powershell
uv run python desktop/app.py   # or .venv\Scripts\python.exe desktop\app.py
```

Releases are built by [.github/workflows/build-portable.yml](.github/workflows/build-portable.yml)
with [PyCrucible](https://github.com/razorblade23/PyCrucible): a ~7 MB
`ErinaRTChat.exe` embedding uv + the sources. Extract it anywhere writable and
run it — first launch uv-syncs dependencies and downloads models next to the
exe (progress in-window); later launches start instantly. Windows 10 may need
the Microsoft Edge WebView2 runtime. (`portable/build.ps1` remains as an
alternative PyInstaller freeze.)

## Known limits

- English only.
- The judge's full turn request (a dozen questions over the call state) is the slow
  path on CPU: the GGUF decision server answers it in well under a second warm, while
  the in-process torch Julia-1 needs ~3–4 s. Either way the turn is decided by the
  SmartTurn sound model when it is confident (`JEV_SOUND_RULE=or`), so replies are not
  held back; the judge's answer lands in the background.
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
