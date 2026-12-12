# Build the portable Erina app: PyInstaller --onedir freeze of desktop/app.py
# (pywebview window + rtchat server + llama.cpp launcher), asset copy, and a zip
# in dist\. First launch of the built app downloads models (progress shown in
# the window; see desktop/first_run.py). ~several GB total; extract the zip to a
# WRITABLE folder (models/.env/voices are written next to the exe).
#
# Requires: uv + the project venv (scripts/setup.ps1). The freeze collects the
# native stacks the shipped preset uses (CPU torch for nano-tts, transcribe.cpp
# wheels, Qt WebEngine; the judge runs over HTTP via the GGUF decision server);
# if PyInstaller reports a missing hidden import on your machine, add it to
# $collect below and rerun. This script was written against the dev venv; the
# from-source launcher (desktop/app.py) is the reference behavior.
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root

# Native tools write progress to stderr; PS 5.1 + 'Stop' would abort on the
# first line. Run them under 'Continue' and check $LASTEXITCODE explicitly.
$ErrorActionPreference = 'Continue'

uv pip install pyinstaller 2>&1 | Select-Object -Last 1
if ($LASTEXITCODE -ne 0) { throw "pyinstaller install failed" }
# CPU torch: the lock's PyPI wheel bundles CUDA (~5 GB installed); both the
# nano-tts voice and (optionally) the in-process judge run on CPU torch, so
# force the CPU wheel before freezing (much smaller artifact).
uv pip install --force-reinstall "torch==2.15.0" --index-url https://download.pytorch.org/whl/cpu 2>&1 | Select-Object -Last 1
if ($LASTEXITCODE -ne 0) { throw "CPU torch install failed" }
# The CUDA wheel's nvidia-* companion packages stay orphaned after the CPU
# reinstall and PyInstaller would bundle ~700 MB of unused CUDA libraries.
$nv = (uv pip list 2>$null | Select-String -Pattern '^nvidia-').Line | ForEach-Object { ($_ -split '\s+')[0] }
if ($nv) { uv pip uninstall $nv 2>&1 | Select-Object -Last 1 }
$pyi = ".venv\Scripts\pyinstaller.exe"

$collect = @(
    '--collect-all', 'jev_interaction',
    '--collect-submodules', 'rtchat_adapters',
    '--collect-submodules', 'transformers',
    '--collect-submodules', 'kernels',
    '--collect-all', 'transcribe_cpp',
    '--collect-all', 'transcribe_cpp_native_cu12',
    '--collect-all', 'ten_vad',
    '--collect-all', 'ptts',
    '--collect-all', 'webview',
    '--hidden-import', 'PyQt6.QtWebEngineWidgets',
    '--copy-metadata', 'rtchat',
    '--copy-metadata', 'jev-interaction',
    '--copy-metadata', 'transformers',
    '--collect-all', 'sentencepiece',
    '--hidden-import', 'uvicorn'
)
& $pyi --noconfirm --clean --onedir --windowed --name ErinaRTChat --icon portable\ErinaRTChat.ico @collect `
    --distpath dist --workpath build\pyi desktop\app.py
if ($LASTEXITCODE -ne 0) { throw "pyinstaller failed" }
$ErrorActionPreference = 'Stop'

$out = "dist\ErinaRTChat"
# Runtime assets the frozen code does not embed (paths are repo-relative).
robocopy web "$out\web" /E /XD "$out\web\raven\models" "$out\web\raven\vendor" /NFL /NDL | Out-Null
Copy-Item profiles "$out\profiles" -Recurse -Force
New-Item -ItemType Directory -Force "$out\voice-blends" | Out-Null
Copy-Item voice-blends\af_erina1.pt "$out\voice-blends\" -ErrorAction SilentlyContinue
Copy-Item .env.example "$out\" -Force
# Bundle llama.cpp so first launch only downloads models, not engines.
if (Test-Path vendor\llama.cpp\llama-server.exe) {
    robocopy vendor\llama.cpp "$out\vendor\llama.cpp" /E /NFL /NDL | Out-Null
}
Write-Host "Built $out - trimming unused binaries, then zipping..."
Remove-Item "$out\_internal\PyQt6\Qt6\translations" -Recurse -Force -ErrorAction SilentlyContinue
Remove-Item "$out\_internal\transcribe_cpp_native_cu12\_native\ggml-cuda.dll" -Force -ErrorAction SilentlyContinue
Get-ChildItem "$out\_internal\transcribe_cpp_native_cu12\_native\cudart*" -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
Compress-Archive -Path "$out\*" -DestinationPath "dist\ErinaRTChat-portable.zip" -Force
Write-Host "Done: dist\ErinaRTChat-portable.zip"
Write-Host "Note: web\raven browser-engine models (165 MB) are NOT bundled; run scripts\prepare_raven_web.ps1 inside the extracted folder if you enable RAVEN_BROWSER=1."
# robocopy exits 0..7 on success (1 = files copied); don't let it fail the step.
$global:LASTEXITCODE = 0
