#!/usr/bin/env sh
# The call server and page on http://localhost:8080 (single persona: Erina).
# The language model must already be up (scripts/start_llm.sh).
set -eu
cd "$(dirname "$0")/.."
export PYTHONUTF8=1
exec .venv/bin/python -m rtchat_adapters.server_main --port "${PORT:-8080}"
