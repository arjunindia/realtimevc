# Stage the PocketTTS-RAVEN browser engine assets into web/raven/ (WASM engine,
# JS tokenizer, optimized ONNX models). Needed only for browser-side Raven TTS
# (TTS_PROVIDER=raven); the server-side providers work without this.
# Source models are the brotli-compressed web set shipped in the
# pocket-tts-raven repo (tools/pocket-tts-raven, cloned here if missing).
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..

if (-not (Test-Path "tools\pocket-tts-raven\webdemo\vendor\ptt\pocket_tts_wasm.mjs")) {
    git clone --depth 1 https://github.com/pkalogiros/pocket-tts-raven.git tools\pocket-tts-raven
}
uv pip install brotli 2>&1 | Select-Object -Last 1
$env:PYTHONUTF8 = "1"
.venv\Scripts\python.exe scripts\prepare_raven_web.py
