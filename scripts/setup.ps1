# One-shot setup: Python env (uv), pinned deps, Julia editable install, transcribe.cpp
# wheels, models, llama.cpp, and .env. Idempotent; safe to re-run.
#   .\scripts\setup.ps1          core models
#   .\scripts\setup.ps1 -All     + optional ASR models
param([switch]$All)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { throw 'uv not found: install from https://docs.astral.sh/uv/' }

Write-Host '== Python 3.11 + locked deps'
uv python install 3.11
uv sync

Write-Host '== Julia editable install (after models download)'
# Models first (Julia repo is needed for the editable install); llama.cpp below.
if ($All) { & (Join-Path $PSScriptRoot 'download_models.ps1') -All } else { & (Join-Path $PSScriptRoot 'download_models.ps1') }
uv pip install -e models\Julia-1

Write-Host '== transcribe.cpp wheels (pinned release; PyPI names differ per platform)'
$plat = 'win_amd64'
$wheels = @(
    'https://github.com/handy-computer/transcribe.cpp/releases/download/v0.6.0/transcribe_cpp-0.6.0-py3-none-any.whl',
    "https://github.com/handy-computer/transcribe.cpp/releases/download/v0.6.0/transcribe_cpp_native_cu12-0.6.0-py3-none-$plat.whl"
)
uv pip install @wheels
if ($LASTEXITCODE -ne 0) { Write-Warning 'transcribe.cpp wheel install failed; streaming ASRs unavailable, segment ASRs (whistle/cohere via API?) unaffected. See scripts/setup.ps1.' }

Write-Host '== llama.cpp'
& (Join-Path $PSScriptRoot 'fetch_llama.ps1')

if (-not (Test-Path '.env')) { Copy-Item '.env.example' '.env'; Write-Host 'Wrote .env from .env.example' }

Write-Host ''
Write-Host 'Setup complete. Start two terminals:'
Write-Host '  .\scripts\start_llm.ps1'
Write-Host '  .\scripts\run.ps1   then open http://localhost:8080'
