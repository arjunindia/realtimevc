"""Compact HF probe for candidate LLM repos: GGUF files/sizes, license, downloads."""
import httpx

REPOS = [
    "Anon170/LFM3-1.7B-RP",
    "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-2GB",
]

for repo in REPOS:
    try:
        r = httpx.get(f"https://huggingface.co/api/models/{repo}?blobs=true", timeout=60, follow_redirects=True)
        r.raise_for_status()
        d = r.json()
    except Exception as e:  # noqa: BLE001
        print(f"== {repo}: FAIL {type(e).__name__} {e}")
        continue
    card = d.get("cardData") or {}
    gg = d.get("gguf") or {}
    print(f"\n== {repo}")
    print(f"  license={card.get('license')} downloads={d.get('downloads')} gated={d.get('gated')}")
    print(f"  gguf: arch={gg.get('architecture')} total={gg.get('total')} ctx={gg.get('context_length')}")
    sibs = d.get("siblings") or []
    ggufs = [(s.get("rfilename"), s.get("size")) for s in sibs if str(s.get("rfilename", "")).endswith(".gguf")]
    for name, size in sorted(ggufs, key=lambda x: x[1] or 0)[:14]:
        print(f"    {name}  {size / 1e9:.2f} GB" if size else f"    {name}")
    if not ggufs:
        others = [s.get("rfilename") for s in sibs][:12]
        print("  (no gguf siblings; files:", others, ")")
