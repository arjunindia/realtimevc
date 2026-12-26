# The local language model on llama-server (OpenAI-compatible, port 8081), the RTX 2050.
# LLAMA_NGL: layers offloaded to GPU (default 99 = all; 0 = CPU-only machines).
$root = Split-Path $PSScriptRoot -Parent
$exe = Join-Path $root 'vendor\llama.cpp\llama-server.exe'
$model = Join-Path $root 'models\tsundere-qwen3.5-2b\model_q4_k_m.gguf'
$ngl = $env:LLAMA_NGL; if (-not $ngl) { $ngl = '99' }
& $exe -m $model -a erina-llm --port 8081 -ngl $ngl -c 8192 --jinja --min-p 0 -fa on
