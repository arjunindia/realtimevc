"""Stage PocketTTS-RAVEN web assets into web/raven/ for browser-side TTS.

Source: a clone of https://github.com/pkalogiros/pocket-tts-raven in
tools/pocket-tts-raven (scripts/prepare_raven_web.ps1 clones it if missing).
The repo ships brotli-compressed optimized ONNX models in webdemo/models/;
these are the delta-KV + merged-flow graphs the WASM engine runs. Decompressed
here, plus the vendored WASM engine and the JS tokenizer.

Requires: brotli (uv pip install brotli). Re-running is idempotent.
"""
import os
import pathlib
import shutil
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
SRC = pathlib.Path(os.getenv("RAVEN_SRC", REPO / "tools" / "pocket-tts-raven"))
WEBDEMO = SRC / "webdemo"
DEST = REPO / "web" / "raven"

MODELS = [
    "flow_lm_main_delta_attn_flow_int8.onnx",
    "mimi_decoder_delta_int8.onnx",
    "text_conditioner.onnx",
    "mimi_encoder.onnx",  # fetched lazily by the worker only when cloning
]
PLAIN = ["bos_before_voice.npy", "spm_vocab.json"]


def main() -> int:
    if not (WEBDEMO / "vendor" / "ptt" / "pocket_tts_wasm.mjs").is_file():
        print(f"missing {WEBDEMO} - clone pocket-tts-raven into tools/ first", file=sys.stderr)
        return 1
    import brotli

    (DEST / "models").mkdir(parents=True, exist_ok=True)
    (DEST / "vendor").mkdir(parents=True, exist_ok=True)
    for name in MODELS:
        src = WEBDEMO / "models" / f"{name}.br"
        dst = DEST / "models" / name
        if dst.is_file() and dst.stat().st_size > 0 and dst.stat().st_mtime >= src.stat().st_mtime:
            print(f"skip {name} (up to date)")
            continue
        print(f"decompress {name} ...", flush=True)
        dst.write_bytes(brotli.decompress(src.read_bytes()))
    for name in PLAIN:
        shutil.copy2(WEBDEMO / "models" / name, DEST / "models" / name)
    for name in ("pocket_tts_wasm.mjs", "pocket_tts_wasm.wasm"):
        shutil.copy2(WEBDEMO / "vendor" / "ptt" / name, DEST / "vendor" / name)
    shutil.copy2(WEBDEMO / "src" / "engine" / "tokenizer.js", DEST / "tokenizer.js")
    total = sum(f.stat().st_size for f in (DEST / "models").iterdir() if f.is_file())
    print(f"staged web/raven assets ({total / 1e6:.0f} MB models) from {SRC}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
