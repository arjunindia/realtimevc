# Local test: wag-2b (Qwen3.5-2B puppygirl finetune) on llama-server port 8081.
# Use with: $env:RTCHAT_PROFILE='wag.yaml'; .\scripts\run.ps1  (and stop the normal LLM first)
$root = Split-Path $PSScriptRoot -Parent
$exe = Join-Path $root 'vendor\llama.cpp\llama-server.exe'
$model = Join-Path $root 'models\wag-2b\wag-q4_k_m.gguf'
$ngl = $env:LLAMA_NGL; if (-not $ngl) { $ngl = '99' }
& $exe -m $model -a erina-llm --port 8081 -ngl $ngl -c 8192 --jinja --min-p 0 -fa on
