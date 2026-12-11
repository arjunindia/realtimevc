#!/usr/bin/env sh
# One-shot setup: Python env (uv), pinned deps, Julia editable install, transcribe.cpp
# wheels, models, llama.cpp, and .env. Idempotent; safe to re-run.
#   ./scripts/setup.sh          core models
#   ./scripts/setup.sh --all    + optional ASR models
set -eu
cd "$(dirname "$0")/.."

command -v uv >/dev/null 2>&1 || { echo "uv not found: install from https://docs.astral.sh/uv/" >&2; exit 1; }

echo "== Python 3.11 + locked deps"
uv python install 3.11
uv sync

echo "== Models"
if [ "${1:-}" = "--all" ]; then sh scripts/download_models.sh --all; else sh scripts/download_models.sh; fi

echo "== Julia editable install"
uv pip install -e models/Julia-1

echo "== transcribe.cpp wheels (pinned release)"
case "$(uname -s):$(uname -m)" in
    Linux:x86_64) WHEEL="https://github.com/handy-computer/transcribe.cpp/releases/download/v0.6.0/transcribe_cpp_native_cu12-0.6.0-py3-none-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl" ;;
    *) WHEEL="" ;;
esac
uv pip install "https://github.com/handy-computer/transcribe.cpp/releases/download/v0.6.0/transcribe_cpp-0.6.0-py3-none-any.whl" ${WHEEL:+"$WHEEL"} \
    || echo "WARNING: transcribe.cpp wheel install failed; streaming ASRs unavailable." >&2

echo "== llama.cpp"
sh scripts/fetch_llama.sh

[ -f .env ] || { cp .env.example .env; echo "Wrote .env from .env.example"; }

echo ""
echo "Setup complete. Start two terminals:"
echo "  ./scripts/start_llm.sh"
echo "  ./scripts/run.sh   then open http://localhost:8080"
