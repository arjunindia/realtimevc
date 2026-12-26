# Download models into models/. Core set only unless -All (adds the optional ASRs).
param([switch]$All)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root

$hf = Join-Path $root '.venv\Scripts\hf.exe'
if (-not (Test-Path $hf)) { $hf = 'uvx'; $hfArgs = @('--from', 'huggingface_hub', 'hf') } else { $hfArgs = @() }
function Download($repo, $dir, $args_) {
    Write-Host "== $repo -> $dir"
    & $hf @hfArgs download $repo @args_ --local-dir $dir | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "download failed: $repo" }
}

Download 'tinyopsec/tsundere-qwen3.5-2b-GGUF' 'models\tsundere-qwen3.5-2b' @('model_q4_k_m.gguf')
Download 'felipemarts/my-offline-girlfriend-1.7B-GGUF' 'models\offline-girlfriend-1.7b' @('my-offline-girlfriend-1.7B-Q4_K_M.gguf')
Download 'mradermacher/eunoia-1.7b-GGUF' 'models\eunoia-1.7b' @('eunoia-1.7b.Q8_0.gguf')
Download 'SupersonicLabs/Julia-1' 'models\Julia-1' @()
Download 'handy-computer/cohere-transcribe-2.0-nano-gguf' 'models\cohere-nano' @('cohere-transcribe-2.0-nano-Q8_0.gguf')
Download 'handy-computer/nemotron-speech-streaming-en-0.6b-gguf' 'models\nemotron-streaming' @('nemotron-speech-streaming-en-0.6b-Q8_0.gguf')
Download 'drmhse/nano-edge-tts-standalone' 'models\nano-edge-tts' @('--include', 'nano_*.py', '--include', 'config.json', '--include', 'nano-tts.safetensors', '--include', 'frontend/*')

if ($All) {
    Download 'handy-computer/parakeet-unified-en-0.6b-gguf' 'models\parakeet-unified' @('parakeet-unified-en-0.6b-Q8_0.gguf')
    Download 'handy-computer/moonshine-streaming-medium-gguf' 'models\moonshine-streaming-medium' @('moonshine-streaming-medium-Q8_0.gguf')
    Download 'handy-computer/moonshine-streaming-small-gguf' 'models\moonshine-streaming-small' @('moonshine-streaming-small-Q8_0.gguf')
    Download 'futo-org/asr4all-l' 'models\asr4all-l' @()
}
Write-Host "Models ready under models\"
