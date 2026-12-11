# Fetch a prebuilt llama.cpp (pinned) into vendor/llama.cpp.
# Variant: $env:LLAMA_VARIANT = cuda (default) | cpu | vulkan. Override version: $env:LLAMA_TAG.
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$tag = $env:LLAMA_TAG; if (-not $tag) { $tag = 'b13171' }
$variant = $env:LLAMA_VARIANT; if (-not $variant) { $variant = 'cuda' }

$rel = Invoke-RestMethod "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/$tag"
function Pick($pattern) {
    $a = $rel.assets | Where-Object { $_.name -match $pattern } | Select-Object -First 1
    if (-not $a) { throw "no llama.cpp asset matching $pattern in $tag (see https://github.com/ggml-org/llama.cpp/releases/tag/$tag)" }
    $a
}
$dest = Join-Path $root 'vendor\llama.cpp'
New-Item -ItemType Directory -Force -Path $dest, (Join-Path $root 'vendor') | Out-Null
function Fetch($asset) {
    $zip = Join-Path $root ("vendor\" + $asset.name)
    Write-Host "== $($asset.name)"
    Invoke-WebRequest $asset.browser_download_url -OutFile $zip
    Expand-Archive -Force $zip $dest
    Remove-Item $zip
}
if ($variant -eq 'cuda') { Fetch (Pick 'bin-win-cuda-.*-x64\.zip$'); Fetch (Pick 'cudart-llama-bin-win-cuda-.*-x64\.zip$') }
elseif ($variant -eq 'vulkan') { Fetch (Pick 'bin-win-vulkan-x64\.zip$') }
else { Fetch (Pick 'bin-win-cpu-x64\.zip$') }
Write-Host "llama-server ready in vendor\llama.cpp"
