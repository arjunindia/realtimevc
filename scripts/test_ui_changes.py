import httpx

base = "http://127.0.0.1:8080"
idx = httpx.get(base + "/", timeout=15).text
print("hero tagline gone:", "End-to-end interactive instinct" not in idx)
print("brand-mark gone:", "brand-mark" not in idx)
print("footer providers gone:", 'id="providers"' not in idx and "Built on Jev" not in idx)
print("static prompt section gone:", "promptEditor" not in idx)

s = httpx.get(base + "/api/settings", timeout=15).json()
refs = s.get("references") or []
print("references:", [(r.get("id"), r.get("title")) for r in refs])
if refs:
    print("ref values:", refs[0].get("values"))
steps = [st.get("id") for st in s.get("steps", [])]
print("steps (server-side, persona injected client-side):", steps)

js = httpx.get(base + "/settings.js", timeout=15).text
print("settings.js has persona step:", "bodyPersona" in js and "r_persona" in js)
h = httpx.get(base + "/api/health", timeout=15)
print("health:", h.status_code, h.json().get("ready"), h.json().get("providers", {}).get("asr"))
