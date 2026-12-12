"""Erina desktop launcher (portable app entry point).

Opens a native window (pywebview/WebView2). On first launch it downloads the
preset's models/binaries with an in-window progress page, writes the preset
.env, then boots llama.cpp + the rtchat server and loads the normal UI in the
window (no browser tab). Run from source: .venv\\Scripts\\python.exe desktop\\app.py
Frozen build: see portable/build.ps1.
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import threading
import time

# UTF-8 mode must be set before the interpreter starts: some loaders (nano-tts
# config.json) open files with the locale encoding (cp1252 on US Windows) and
# crash on UTF-8 bytes. Re-exec once with PYTHONUTF8=1 when it is missing
# (e.g. double-clicked app without the env var).
if os.environ.get("PYTHONUTF8") != "1" and not os.environ.get("_RTCHAT_UTF8_RELAUNCHED"):
    os.environ["PYTHONUTF8"] = "1"
    os.environ["_RTCHAT_UTF8_RELAUNCHED"] = "1"
    _self = [sys.executable]
    if not getattr(sys, "frozen", False):
        _self.append(str(pathlib.Path(__file__).resolve()))
    _self += sys.argv[1:]
    subprocess.Popen(_self)
    sys.exit(0)

ROOT = pathlib.Path(sys.executable).parent if getattr(sys, "frozen", False) \
    else pathlib.Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
os.environ.setdefault("JEV_HOME", str(ROOT))
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("QT_API", "pyqt6")

PRESET_ENV = """\
# Erina (rtchat) preset: local stack, no API keys anywhere.
ASR_PROVIDER=cohere
TTS_PROVIDER=phonon
JEV_PRESET=rtchat
JEV_SOUND_RULE=or
JULIA_MODEL=models/Julia-1
JULIA_CPU_THREADS=4
JEV_URL=http://127.0.0.1:8099/v1/systemone
JEV_API_KEY=local
HF_HUB_OFFLINE=1
TRANSFORMERS_OFFLINE=1
LLM_BASE_URL=http://127.0.0.1:8081/v1
LLM_API_KEY=local
LLM_MODEL=erina-llm
LLM_TEMPERATURE=0.8
LLM_EXTRA_BODY={"chat_template_kwargs": {"enable_thinking": false}}
NANO_TTS_MODEL=models/nano-edge-tts
NANO_TTS_VOICE=af_heart
NANO_PITCH_MODE=psola
NANO_PITCH_UP=1.12
RAVEN_VOICE=erina
RAVEN_TEMPERATURE=0.7
RAVEN_LSD_STEPS=1
RAVEN_BROWSER=0
PHONON_VOICE=phonon-clone2
PHONON_QUANT=q8_0
"""

SETUP_HTML = """<!DOCTYPE html><html><head><meta charset="utf-8"><style>
body{margin:0;height:100vh;display:flex;align-items:center;justify-content:center;
background:#141014;color:#f5e9ef;font-family:system-ui,sans-serif}
.box{width:min(560px,86vw);text-align:center}
h1{font-size:26px;margin:0 0 6px}.sub{opacity:.75;margin-bottom:28px}
.bar{height:14px;border-radius:8px;background:#2c2229;overflow:hidden}
.fill{height:100%;width:0%;background:#f472b6;transition:width .2s}
#label{margin-top:14px;min-height:1.2em;font-size:14px;opacity:.9}
#log{margin-top:18px;text-align:left;font-size:12px;opacity:.55;max-height:120px;overflow:hidden}
</style></head><body><div class="box">
<h1>Erina</h1><div class="sub">First launch: downloading the voice stack (one time)…</div>
<div class="bar"><div class="fill" id="fill"></div></div>
<div id="label">Preparing…</div><div id="log"></div></div>
<script>
window.setProgress = (pct, label) => {
  document.getElementById('fill').style.width = pct.toFixed(1) + '%';
  document.getElementById('label').textContent = label;
  const log = document.getElementById('log');
  const div = document.createElement('div'); div.textContent = label;
  log.prepend(div); while (log.children.length > 6) log.lastChild.remove();
};
</script></body></html>"""

_window = None
_CHILDREN: list[subprocess.Popen] = []
_CLOSING = False
_DETACHED = (getattr(subprocess, "DETACHED_PROCESS", 0x8) | getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)) \
    if os.name == "nt" else 0


def _log(msg: str) -> None:
    """Progress to the shell (if any) and app.log — closing can take a few
    seconds while local servers stop, and silence reads as a hang."""
    print(msg, flush=True)
    try:
        with open(ROOT / "app.log", "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%H:%M:%S')} {msg}\n")
    except Exception:  # noqa: BLE001
        pass


def _terminate_children() -> None:
    global _CLOSING
    if _CLOSING:
        return
    _CLOSING = True
    _log("Closing Erina… stopping local servers")
    for proc in _CHILDREN:
        try:
            if proc.poll() is None:
                proc.terminate()
                _log(f"  stopped pid {proc.pid}")
        except Exception:  # noqa: BLE001
            pass
    for proc in _CHILDREN:
        try:
            proc.wait(timeout=3)
        except Exception:  # noqa: BLE001
            try:
                proc.kill()
                _log(f"  killed pid {proc.pid}")
            except Exception:  # noqa: BLE001
                pass
    _log("Local servers stopped.")


def _progress(done: int, total: int, label: str) -> None:
    pct = (100.0 * done / total) if total else 0.0
    if _window is not None:
        try:
            _window.evaluate_js(f"setProgress({pct:.1f}, {json.dumps(label)})")
        except Exception:  # noqa: BLE001 - window gone; downloads continue
            pass


def _load_env_file() -> None:
    """Apply ROOT/.env over the process env (a stray inherited TTS_PROVIDER etc.
    must not silently override the user's saved settings)."""
    path = ROOT / ".env"
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")
        os.environ[key.strip()] = value


def _log_error(where: str, exc: BaseException) -> None:
    import traceback

    try:
        with open(ROOT / "app-error.log", "a", encoding="utf-8") as f:
            f.write(f"\n=== {where} {time.strftime('%H:%M:%S')} ===\n")
            f.write(traceback.format_exc())
    except Exception:  # noqa: BLE001 - logging must never mask the real error
        pass


def _ensure_transcribe() -> None:
    """Install transcribe.cpp wheels into this venv if missing (they are not
    lockfile deps — see pyproject note). No-op when already importable."""
    try:
        import transcribe_cpp  # noqa: F401
        return
    except ImportError:
        pass
    import shutil

    uv = shutil.which("uv") or next(
        (str(p) for p in (ROOT / "uv.exe", ROOT / "uv") if p.is_file()), None)
    if not uv:
        _progress(100, 100, "Speech engine missing and uv not found — see app-error.log")
        _log_error("bootstrap", RuntimeError("transcribe_cpp missing and no uv available"))
        return
    _progress(0, 1, "Installing speech-recognition engine (one time)…")
    wheels = [
        "https://github.com/handy-computer/transcribe.cpp/releases/download/v0.6.0/transcribe_cpp-0.6.0-py3-none-any.whl",
        "https://github.com/handy-computer/transcribe.cpp/releases/download/v0.6.0/transcribe_cpp_native_cu12-0.6.0-py3-none-win_amd64.whl",
    ]
    local = [ROOT / "vendor/transcribe_cpp-0.6.0-py3-none-any.whl",
             ROOT / "vendor/transcribe_cpp_native_cu12-0.6.0-py3-none-win_amd64.whl"]
    if all(w.is_file() for w in local):
        wheels = [str(w) for w in local]
    subprocess.run([uv, "pip", "install", "--python", sys.executable, *wheels], cwd=ROOT, check=False)


def _start_llama() -> subprocess.Popen:
    exe = ROOT / "vendor/llama.cpp/llama-server.exe"
    model = ROOT / "models/offline-girlfriend-1.7b/my-offline-girlfriend-1.7B-Q4_K_M.gguf"
    log = open(ROOT / "llama.log", "ab")
    proc = subprocess.Popen(
        [str(exe), "-m", str(model), "-a", "erina-llm", "--port", "8081",
         "-ngl", "99", "-c", "8192", "--jinja", "--min-p", "0", "-fa", "on"],
        cwd=ROOT, stdout=log, stderr=log, creationflags=_DETACHED)
    _CHILDREN.append(proc)
    return proc


def _start_judge_llama() -> None:
    """Decision-model server (Julia-1 GGUF) when JEV_URL points at it."""
    if not (os.getenv("JEV_URL") or "").strip():
        return
    gguf = ROOT / "models/julia-gguf/Julia-1-Q8_0.gguf"
    if not gguf.is_file():
        return
    exe = ROOT / "vendor/llama.cpp/llama-server.exe"
    log = open(ROOT / "judge.log", "ab")
    _CHILDREN.append(subprocess.Popen(
        [str(exe), "-m", str(gguf), "--port", "8099", "-ngl", "99", "--host", "127.0.0.1",
         "--batch-size", "2048", "--ubatch-size", "2048"],  # Jev turn requests exceed the 512 default
        cwd=ROOT, stdout=log, stderr=log, creationflags=_DETACHED))


def _start_server() -> None:
    try:
        from rtchat_adapters import server_main as sm
        sm._install_patches()
        from jev_interaction.server import app as appmod
        sm._add_prompt_routes(appmod.app)
        import uvicorn
        uvicorn.run(appmod.app, host="127.0.0.1", port=8080, log_level="warning")
    except BaseException as e:  # noqa: BLE001 - a daemon thread must not die silently
        _log_error("server", e)
        _progress(100, 100, f"Server error (see app-error.log): {e}")


def _bootstrap() -> None:
    try:
        _bootstrap_inner()
    except BaseException as e:  # noqa: BLE001 - surface failures in the window + log
        _log_error("bootstrap", e)
        _progress(100, 100, f"Startup error (see app-error.log): {e}")


def _bootstrap_inner() -> None:
    import httpx

    from desktop.first_run import download_all

    _progress(0, 1, "Checking downloads…")
    result = download_all(ROOT, _progress)
    env_path = ROOT / ".env"
    if not env_path.is_file():
        env_path.write_text(PRESET_ENV, encoding="utf-8")
    _load_env_file()
    _ensure_transcribe()
    _progress(100, 100, f"Downloads ready ({result['downloaded']} files). Starting Erina…")
    _start_llama()
    _start_judge_llama()
    threading.Thread(target=_start_server, daemon=True, name="rtchat-server").start()
    deadline = time.time() + 300
    while time.time() < deadline:
        try:
            h = httpx.get("http://127.0.0.1:8080/api/health", timeout=5).json()
            if h.get("ready"):
                break
        except Exception:  # noqa: BLE001 - server still booting
            pass
        time.sleep(2)
    if _window is not None:
        _window.load_url("http://127.0.0.1:8080/")
        for _ in range(40):  # nudge titlebar injection once the bridge is ready
            time.sleep(0.5)
            try:
                _window.evaluate_js("window.__rtBuildTitlebar && window.__rtBuildTitlebar()")
            except Exception:  # noqa: BLE001 - page may still be navigating
                pass


class _WindowApi:
    """JS bridge for the frameless titlebar buttons (see client.js)."""

    def minimize(self) -> None:
        if _window is not None:
            _window.minimize()

    def maximize(self) -> None:
        if _window is not None:
            if _window.is_maximized:
                _window.restore()
            else:
                _window.maximize()

    def close(self) -> None:
        if _window is not None:
            _window.destroy()


def main() -> None:
    global _window
    import webview

    _window = webview.create_window(
        "Erina — rtchat", html=SETUP_HTML, width=1100, height=780, min_size=(900, 620),
        frameless=True, js_api=_WindowApi())
    _window.events.closed += _terminate_children
    if os.getenv("RTCHAT_PORTABLE") == "1" and os.name == "nt":
        try:  # hide the runner console; the app window is the interface
            import ctypes
            ctypes.windll.kernel32.ShowWindow(ctypes.windll.kernel32.GetConsoleWindow(), 0)
        except Exception:  # noqa: BLE001
            pass
    threading.Thread(target=_bootstrap, daemon=True, name="first-run").start()
    # Backend order: WinForms/WebView2 first (Chromium mic enumeration works —
    # QtWebEngine often sees no input device on Windows). Qt is the fallback
    # for frozen builds where pythonnet cannot load (and for non-Windows).
    try:
        webview.start()
    except Exception:
        webview.start(gui="qt")
    finally:
        _terminate_children()
        _log("Erina closed. Bye!")
        # Guarantee exit: library threads (ASR workers, uvicorn) may be
        # non-daemon and would otherwise keep the shell alive after the
        # window is gone.
        os._exit(0)


if __name__ == "__main__":
    main()
