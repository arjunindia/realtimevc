#!/usr/bin/env sh
# Fetch a prebuilt llama.cpp (pinned) into vendor/llama.cpp.
# Variant: LLAMA_VARIANT=cuda (default on Linux) | cpu | vulkan. Override: LLAMA_TAG.
set -eu
cd "$(dirname "$0")/.."
TAG="${LLAMA_TAG:-b13171}"
OS="$(uname -s)"; ARCH="$(uname -m)"
VARIANT="${LLAMA_VARIANT:-cuda}"
case "$OS" in Darwin) VARIANT="${LLAMA_VARIANT:-cpu}" ;; esac

API="https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/$TAG"
ASSETS="$(curl -fsSL "$API")"
pick() {  # $1 = extended regex over asset names
    printf '%s' "$ASSETS" | grep -o '"name": "[^"]*"' | sed 's/.*: "//; s/"$//' | grep -E "$1" | head -1
}
mkdir -p vendor/llama.cpp
fetch() {
    name="$(pick "$1")"
    [ -n "$name" ] || { echo "no llama.cpp asset matching $1 in $TAG" >&2; exit 1; }
    echo "== $name"
    curl -fsSL -o "vendor/$name" "https://github.com/ggml-org/llama.cpp/releases/download/$TAG/$name"
    case "$name" in
        *.zip) unzip -oq "vendor/$name" -d vendor/llama.cpp ;;
        *.tar.gz) tar -xzf "vendor/$name" -C vendor/llama.cpp ;;
    esac
    rm -f "vendor/$name"
}

case "$OS:$ARCH:$VARIANT" in
    Darwin:arm64:*) fetch 'macos-arm64\.zip$' ;;
    Linux:x86_64:cuda) fetch '(ubuntu|linux)-x64.*cuda|bin-linux.*cuda|cuda.*x64\.zip$'; fetch 'cudart-llama-bin-[^"]*linux[^"]*\.zip$' || true ;;
    Linux:x86_64:vulkan) fetch 'vulkan.*x64\.tar\.gz$' ;;
    Linux:x86_64:*) fetch '(ubuntu|linux)-x64\.tar\.gz$' ;;
    *) echo "unsupported: $OS $ARCH (build from source: https://github.com/ggml-org/llama.cpp)" >&2; exit 1 ;;
esac
chmod +x vendor/llama.cpp/llama-server 2>/dev/null || true
echo "llama-server ready in vendor/llama.cpp"
