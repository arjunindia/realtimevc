#!/usr/bin/env sh
# The local language model on llama-server (OpenAI-compatible, port 8081).
# LLAMA_NGL: layers offloaded to GPU (default 99 = all; 0 = CPU-only machines).
set -eu
cd "$(dirname "$0")/.."
exec vendor/llama.cpp/llama-server \
    -m models/eunoia-1.7b/eunoia-1.7b.Q8_0.gguf \
    -a erina-llm --port 8081 -ngl "${LLAMA_NGL:-99}" -c 8192 --jinja --min-p 0 -fa on
