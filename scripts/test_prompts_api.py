import httpx

h = httpx.get("http://127.0.0.1:8080/api/health", timeout=15)
print("health", h.status_code, h.json().get("ready"), h.json().get("providers"))
p = httpx.get("http://127.0.0.1:8080/api/profiles", timeout=15)
print("profiles:", [(x.get("id") or x.get("path"), x.get("name")) for x in p.json()])
pr = httpx.get("http://127.0.0.1:8080/api/prompts", timeout=15)
d = pr.json()
print("prompts GET:", pr.status_code, repr(d.get("prompt", "")[:60]))
r = httpx.post("http://127.0.0.1:8080/api/prompts", json={"prompt": d["prompt"], "manner": d["manner"]}, timeout=15)
print("prompts POST roundtrip:", r.status_code, r.json().get("prompt") == d["prompt"], r.json().get("manner") == d["manner"])
idx = httpx.get("http://127.0.0.1:8080/", timeout=15).text
print("index has editor:", "promptEditor" in idx, "| title Erina:", "<title>Erina" in idx)
css = httpx.get("http://127.0.0.1:8080/style.css", timeout=15).text
print("css hides picker:", ".picker { display: none" in css)
