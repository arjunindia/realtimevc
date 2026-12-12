# Julia-1 GGUF decision server (judge) on :8099 — used when JEV_URL is set in
# .env. Desktop launcher autostarts this automatically; scripts-flow users run
# this alongside start_llm.ps1 and run.ps1. LLAMA_NGL env: layers on GPU (default 99).
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$ngl = if ($env:LLAMA_NGL) { $env:LLAMA_NGL } else { 99 }
& vendor\llama.cpp\llama-server.exe -m models\julia-gguf\Julia-1-Q8_0.gguf --port 8099 -ngl $ngl --batch-size 2048 --ubatch-size 2048 --host 127.0.0.1
