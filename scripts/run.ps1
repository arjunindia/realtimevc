# The Jev-Interaction call server and page on http://localhost:8080 (single persona: Erina).
# The language model must already be up (scripts/start_llm.ps1).
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$env:PYTHONUTF8 = '1'
& (Join-Path $root '.venv\Scripts\python.exe') -m rtchat_adapters.server_main --port 8080
