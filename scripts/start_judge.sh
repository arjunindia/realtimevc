#!/usr/bin/env bash
# Julia-1 GGUF decision server (judge) on :8099 — used when JEV_URL is set in
# .env. Desktop launcher autostarts this automatically; scripts-flow users run
# this alongside start_llm.sh and run.sh. LLAMA_NGL env: layers on GPU (default 99).
set -euo pipefail
cd "$(dirname "$0")/.."
exec vendor/llama.cpp/llama-server -m models/julia-gguf/Julia-1-Q8_0.gguf --port 8099 -ngl "${LLAMA_NGL:-99}" --batch-size 2048 --ubatch-size 2048 --host 127.0.0.1
