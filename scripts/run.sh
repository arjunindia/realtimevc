#!/usr/bin/env sh
# The Jev-Interaction call server and page on http://localhost:8080.
# The language model must already be up (scripts/start_llm.sh).
set -eu
cd "$(dirname "$0")/.."
export PYTHONUTF8=1
exec .venv/bin/jev-interaction serve --port "${PORT:-8080}"
