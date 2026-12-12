"""First-run dependency downloader for the portable Erina app.

Downloads exactly the rtchat preset (mirrors scripts/download_models.ps1 +
scripts/fetch_llama.ps1 + the Raven bundle from prepare_models.sh):
LLM GGUF, Julia-1 judge, Cohere ASR, nano-tts, llama.cpp binaries, and the
Raven ONNX bundle + Python driver. Everything already present (matching size)
is skipped. Progress is reported via callback(done_bytes, total_bytes, label).
"""
from __future__ import annotations

import fnmatch
import pathlib
import re
import zipfile

import httpx

HF = "https://huggingface.co"
RAVEN_BUNDLE = f"{HF}/KevinAHM/pocket-tts-onnx/resolve/main/onnx/english_2026-04"
RAVEN_FILES = {  # sha256-pinned in pocket-tts-raven's tools/prepare_models.sh
    "tokenizer.model": "d461765ae179566678c93091c5fa6f2984c31bbe990bf1aa62d92c64d91bc3f6",
    "text_conditioner.onnx": "4ecee995fb69f85c7a7493d11f7b5ee15d9950facc7ab3f5c9c49ef1e03847bb",
    "mimi_encoder.onnx": "853e2ca623b8782d94c3745ec6133bfdff7ce33d9b11128bd29ea03f28d76e3d",
    "flow_lm_main_int8.onnx": "f9bd8106b79a0192c1c43399ab938fb24900a95c1c599870d75a884e99000116",
    "flow_lm_flow_int8.onnx": "3dd781ee5abee9e195320bf0106bebd6372a852b3b36352524ee78b40554635d",
    "mimi_decoder_int8.onnx": "3630450a3297a101792a6ac66619ebc70ab916b265e6220c2afaef8b1673f925",
    "bos_before_voice.npy": "f46edf4f7007b7ba4ea58831f49d003e59e167b4641c44bb3addfe9231a780b1",
}
LLAMA_TAG = "b13171"


def _hf_files(repo: str, include: list[str] | None) -> list[tuple[str, int | None]]:
    """(filename, size) for a HF repo, optionally filtered by fnmatch patterns."""
    from huggingface_hub import HfApi

    info = HfApi().model_info(repo, files_metadata=True)
    out = []
    for s in info.siblings or []:
        if include and not any(fnmatch.fnmatch(s.rfilename, p) for p in include):
            continue
        out.append((s.rfilename, s.size))
    return out


def build_items(root: pathlib.Path) -> list[dict]:
    """All preset artifacts as download items: url, dest, size, sha256, label."""
    items: list[dict] = []

    def hf(repo, dest_dir, files=None, include=None, label=""):
        for name, size in (files or _hf_files(repo, include)):
            items.append({"label": label or name, "url": f"{HF}/{repo}/resolve/main/{name}",
                          "dest": root / dest_dir / name, "size": size, "sha256": None})

    hf("felipemarts/my-offline-girlfriend-1.7B-GGUF", "models/offline-girlfriend-1.7b",
       [("my-offline-girlfriend-1.7B-Q4_K_M.gguf", None)], label="Language model (Erina, 1.7B)")
    hf("ggml-org/Julia-1-GGUF", "models/julia-gguf",
       [("Julia-1-Q8_0.gguf", None)], label="Julia-1 judge (GGUF, llama.cpp /v1/systemone)")
    hf("handy-computer/cohere-transcribe-2.0-nano-gguf", "models/cohere-nano",
       [("cohere-transcribe-2.0-nano-Q8_0.gguf", None)], label="Cohere ASR")
    hf("drmhse/nano-edge-tts-standalone", "models/nano-edge-tts",
       include=["nano_*.py", "config.json", "nano-tts.safetensors", "frontend/*"], label="nano-tts voice")
    # Raven server-side runtime: driver + bundle (hash-verified)
    items.append({"label": "Raven driver", "url": "https://raw.githubusercontent.com/pkalogiros/"
                  "pocket-tts-raven/main/pocket_tts_onnx.py",
                  "dest": root / "tools/pocket-tts-raven/pocket_tts_onnx.py", "size": None, "sha256": None})
    for name, sha in RAVEN_FILES.items():
        items.append({"label": "Raven voice-clone runtime", "url": f"{RAVEN_BUNDLE}/{name}",
                      "dest": root / "tools/pocket-tts-raven/onnx/english_2026-04" / name,
                      "size": None, "sha256": sha})
    items.append({"label": "Raven voice-clone runtime", "url": f"{RAVEN_BUNDLE}/bundle.json",
                  "dest": root / "tools/pocket-tts-raven/onnx/english_2026-04/bundle.json",
                  "size": None, "sha256": None})
    # llama.cpp binaries (cuda build, as in scripts/fetch_llama.ps1)
    try:
        rel = httpx.get(f"https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{LLAMA_TAG}",
                        timeout=30, follow_redirects=True).json()
        for pat in (r"bin-win-cuda-.*-x64\.zip$", r"cudart-llama-bin-win-cuda-.*-x64\.zip$"):
            asset = next((a for a in rel.get("assets", []) if re.search(pat, a["name"])), None)
            if asset:
                items.append({"label": "llama.cpp engine", "url": asset["browser_download_url"],
                              "dest": root / "vendor" / asset["name"], "size": asset.get("size"),
                              "sha256": None, "extract_to": root / "vendor/llama.cpp",
                              "skip_if": root / "vendor/llama.cpp/llama-server.exe"})
    except Exception:  # noqa: BLE001 - offline at plan time: items still attempt at download
        pass
    return items


def _is_present(item: dict) -> bool:
    skip = item.get("skip_if")
    if skip and pathlib.Path(skip).is_file():
        return True
    dest = pathlib.Path(item["dest"])
    if not dest.is_file() or dest.stat().st_size == 0:
        return False
    if item.get("sha256"):
        import hashlib
        return hashlib.sha256(dest.read_bytes()).hexdigest() == item["sha256"]
    if item.get("size"):
        return dest.stat().st_size == item["size"]
    return True


def download_all(root: pathlib.Path, on_progress) -> dict:
    """Download every missing item, calling on_progress(done, total, label).

    Returns {"downloaded": n_files, "bytes": n_bytes, "skipped": n_files}.
    """
    items = build_items(root)
    todo = [i for i in items if not _is_present(i)]
    total = sum(i["size"] or 0 for i in todo)
    done = 0
    downloaded = 0
    with httpx.Client(timeout=1800, follow_redirects=True) as client:
        for item in todo:
            dest = pathlib.Path(item["dest"])
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".part")
            on_progress(done, total, f"{item['label']}: {dest.name}")
            got = 0
            with client.stream("GET", item["url"]) as r:
                r.raise_for_status()
                if not item.get("size") and r.headers.get("content-length"):
                    item["size"] = int(r.headers["content-length"])
                    total += item["size"]
                with open(tmp, "wb") as f:
                    for chunk in r.iter_bytes(1 << 20):
                        f.write(chunk)
                        got += len(chunk)
                        on_progress(done + got, total, f"{item['label']}: {dest.name}")
            if item.get("sha256"):
                import hashlib
                digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
                if digest != item["sha256"]:
                    tmp.unlink(missing_ok=True)
                    raise RuntimeError(f"sha256 mismatch for {dest.name}")
            tmp.replace(dest)
            done += got
            downloaded += 1
            if item.get("extract_to"):
                with zipfile.ZipFile(dest) as z:
                    z.extractall(item["extract_to"])
                dest.unlink(missing_ok=True)
    return {"downloaded": downloaded, "bytes": done, "skipped": len(items) - len(todo)}
