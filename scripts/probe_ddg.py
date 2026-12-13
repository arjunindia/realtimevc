"""Check DDG Lite responses for F1 queries (status, snippet counts)."""
import re

import httpx

H = {"User-Agent": "rtchat-grounding/1.0 (local voice chat; github.com/arjunindia/realtimevc)"}
for q in ["F1 race 2026", "latest F1 race winner 2026", "Linkin Park 2026"]:
    r = httpx.get("https://lite.duckduckgo.com/lite/?q=" + q.replace(" ", "+"), headers=H, timeout=15)
    snips = re.findall(r"class=['\"]result-snippet['\"]>(.*?)</td>", r.text, re.S)
    print(q, "status", r.status_code, "len", len(r.text), "snippets", len(snips))
    for s in snips[:2]:
        print("  ", re.sub(r"<[^>]+>", " ", s)[:170].replace("\n", " "))
    if not snips:
        print("  head:", r.text[:300].replace("\n", " "))
