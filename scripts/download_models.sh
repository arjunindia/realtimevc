#!/usr/bin/env sh
# Download models into models/. Core set only unless --all (adds the optional ASRs).
set -eu
cd "$(dirname "$0")/.."

if [ -x .venv/bin/hf ]; then HF=".venv/bin/hf"; elif command -v hf >/dev/null 2>&1; then HF="hf"; else HF="uvx --from huggingface_hub hf"; fi

download() {
    echo "== $1 -> $2"
    shift 2
    # shellcheck disable=SC2086
    $HF download "$REPO" "$@" --local-dir "$DIR"
}

REPO='levanell/tsundere-qwen-v4-1.5B'; DIR='models/tsundere-qwen'; download "$REPO" "$DIR" tsundere-qwen-v4.gguf
REPO='felipemarts/my-offline-girlfriend-1.7B-GGUF'; DIR='models/offline-girlfriend-1.7b'; download "$REPO" "$DIR" my-offline-girlfriend-1.7B-Q4_K_M.gguf
REPO='mradermacher/eunoia-1.7b-GGUF'; DIR='models/eunoia-1.7b'; download "$REPO" "$DIR" eunoia-1.7b.Q8_0.gguf
REPO='SupersonicLabs/Julia-1'; DIR='models/Julia-1'; download "$REPO" "$DIR"
REPO='handy-computer/cohere-transcribe-2.0-nano-gguf'; DIR='models/cohere-nano'; download "$REPO" "$DIR" cohere-transcribe-2.0-nano-Q8_0.gguf
REPO='handy-computer/nemotron-speech-streaming-en-0.6b-gguf'; DIR='models/nemotron-streaming'; download "$REPO" "$DIR" nemotron-speech-streaming-en-0.6b-Q8_0.gguf
REPO='drmhse/nano-edge-tts-standalone'; DIR='models/nano-edge-tts'; download "$REPO" "$DIR" --include 'nano_*.py' --include 'config.json' --include 'nano-tts.safetensors' --include 'frontend/*'

if [ "${1:-}" = "--all" ]; then
    REPO='handy-computer/parakeet-unified-en-0.6b-gguf'; DIR='models/parakeet-unified'; download "$REPO" "$DIR" parakeet-unified-en-0.6b-Q8_0.gguf
    REPO='handy-computer/moonshine-streaming-medium-gguf'; DIR='models/moonshine-streaming-medium'; download "$REPO" "$DIR" moonshine-streaming-medium-Q8_0.gguf
    REPO='handy-computer/moonshine-streaming-small-gguf'; DIR='models/moonshine-streaming-small'; download "$REPO" "$DIR" moonshine-streaming-small-Q8_0.gguf
    REPO='futo-org/asr4all-l'; DIR='models/asr4all-l'; download "$REPO" "$DIR"
fi
echo "Models ready under models/"
