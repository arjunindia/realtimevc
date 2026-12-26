"""rtchat server entry point (`python -m rtchat_adapters.server_main`).

Runs the upstream Jev-Interaction app unchanged except for three deliberate patches,
applied before the app module is imported so its module-level lookups see them:

1. Only Erina exists: `paths.profiles()` returns just profiles/erina.yaml, so the
   picker (also hidden in our web/ copy) has nothing else to offer.
2. Our vendored web/ (picker hidden, prompt editor in Settings) is served instead
   of the package's stock page.
3. GET/POST /api/prompts read/write the persona prompt + manner in erina.yaml.
   The next call picks the change up (profiles are reloaded per call).
"""
from __future__ import annotations

import argparse
import os
import pathlib

from fastapi import Request

from jev_interaction.server import paths

_REPO = pathlib.Path(__file__).resolve().parent.parent
_WEB = _REPO / "web"


def _profile_path() -> pathlib.Path:
    """Active persona YAML. Default: Erina. Override with RTCHAT_PROFILE (name or path) for local tests."""
    raw = os.getenv("RTCHAT_PROFILE", "").strip()
    if raw:
        cand = pathlib.Path(raw)
        if not cand.is_absolute():
            # allow "wag.yaml" / "profiles/wag.yaml"
            cand = (_REPO / "profiles" / raw) if ("/" not in raw and "\\" not in raw) else (_REPO / cand)
        if cand.is_file():
            return cand
    return _REPO / "profiles" / "erina.yaml"


def _only_erina() -> dict[str, pathlib.Path]:
    p = _profile_path()
    return {p.stem: p}


def _install_patches() -> None:
    paths.profiles = _only_erina
    if (_WEB / "index.html").is_file():
        paths.WEB = _WEB
    # The Settings "reference setup" becomes this stack (the current .env values),
    # replacing upstream's global/china cloud templates.
    from jev_interaction.server import settings as _S

    values = {"ASR_PROVIDER": "cohere", "TTS_PROVIDER": "nano",
              "LLM_BASE_URL": "http://127.0.0.1:8081/v1", "LLM_API_KEY": "local",
              "LLM_MODEL": "erina-llm", "LLM_TEMPERATURE": "0.8", "JEV_PRESET": "rtchat"}
    _S.REFERENCES[:] = [{"id": "rtchat", "title": "rtchat default", "title_zh": "rtchat default",
                         "note": "This setup: Cohere ASR + nano TTS + local llama.cpp LLM + Julia judge, all on this machine, no API keys.",
                         "note_zh": "This setup: Cohere ASR + nano TTS + local llama.cpp LLM + Julia judge, all on this machine, no API keys.",
                         "values": values}]
    _S.TEMPLATES.clear()
    _S.TEMPLATES["rtchat"] = values
    _S.TIMING["fields"][0]["options"] = ["rtchat", "recommended", "tested", "default"]
    _S.TIMING["fields"][0]["default"] = "rtchat"


def _add_prompt_routes(app) -> None:
    import yaml
    from fastapi import HTTPException

    @app.middleware("http")
    async def _isolation_headers(request, call_next):
        # Cross-origin isolation: required for SharedArrayBuffer/WASM threads
        # (browser Raven engine). The page and all its assets are same-origin.
        resp = await call_next(request)
        resp.headers["Cross-Origin-Opener-Policy"] = "same-origin"
        resp.headers["Cross-Origin-Embedder-Policy"] = "require-corp"
        resp.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        return resp

    def _load() -> dict:
        profile = _profile_path()
        if not profile.is_file():
            raise HTTPException(404, f"profile not found: {profile.name}")
        data = yaml.safe_load(profile.read_text(encoding="utf-8")) or {}
        return {"name": data.get("name", profile.stem), "task": data.get("task", ""),
                "prompt": data.get("prompt", ""), "manner": data.get("manner", "")}

    @app.get("/api/prompts")
    async def get_prompts():
        return _load()

    @app.get("/api/voices")
    async def list_voices():
        """Clone-voice stems Raven can pick from (Settings -> Voice -> Clone voice)."""
        out = []
        roots = [_REPO / "voices", _REPO / "voice-blends",
                 _REPO / "tools" / "pocket-tts-raven" / "voices"]
        for root in roots:
            if root.is_dir():
                for pat in ("*.wav", "*.mp3", "*.flac", "*.ogg"):
                    for f in sorted(root.glob(pat)):
                        out.append({"name": f.stem, "file": f.name,
                                    "folder": str(root.relative_to(_REPO))})
        return out

    @app.get("/api/grounding")
    async def grounding_events(since: int = 0):
        """Recent grounding lookups for the decision panel (polled by client.js)."""
        from rtchat_adapters.responder import recent_grounding

        events, nxt = recent_grounding(since)
        return {"events": events, "next": nxt}

    @app.get("/api/voices/{stem}")
    async def voice_file(stem: str):
        """Reference-audio bytes for a clone stem (browser engine fetches these)."""
        import re

        from fastapi.responses import FileResponse

        clean = re.sub(r"[^A-Za-z0-9_-]", "-", stem).strip("-") or "voice"
        for root in (_REPO / "voices", _REPO / "voice-blends",
                     _REPO / "tools" / "pocket-tts-raven" / "voices"):
            if root.is_dir():
                for ext in (".wav", ".mp3", ".flac", ".ogg"):
                    f = root / f"{clean}{ext}"
                    if f.is_file():
                        return FileResponse(f)
        raise HTTPException(404, "voice not found")

    @app.post("/api/voices/import")
    async def import_voice(request: Request):
        """Upload a clone reference clip: POST raw audio bytes, ?name=<file name>.

        Lands in voices/<stem><ext> (sanitized), pickable immediately as a Raven
        voice by stem. Same-origin only, 25 MB cap.
        """
        import re

        from jev_interaction.server import app as _appmod

        if not _appmod.same_origin(request.headers.get("origin", ""), request.headers.get("host", "")):
            raise HTTPException(403, "same-origin only")
        raw = request.query_params.get("name", "").replace("\\", "/").rsplit("/", 1)[-1]
        stem, dot, ext = raw.rpartition(".")
        ext = ("." + ext.lower()) if dot else ".wav"
        if ext not in (".wav", ".mp3", ".flac", ".ogg"):
            raise HTTPException(422, f"unsupported audio extension: {ext}")
        clean = re.sub(r"[^A-Za-z0-9_-]", "-", stem or raw).strip("-") or "voice"
        body = await request.body()
        if not body:
            raise HTTPException(422, "empty upload")
        if len(body) > 25_000_000:
            raise HTTPException(413, "clip too large (max 25 MB)")
        dest_dir = _REPO / "voices"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / f"{clean}{ext}"
        dest.write_bytes(body)
        return {"name": clean, "file": dest.name, "folder": "voices", "bytes": len(body)}

    @app.post("/api/prompts")
    async def post_prompts(request: Request):
        from jev_interaction.server import app as _appmod
        if not _appmod.same_origin(request.headers.get("origin", ""), request.headers.get("host", "")):
            raise HTTPException(403, "same-origin only")
        body = await request.json()
        prompt, manner = body.get("prompt"), body.get("manner")
        if not isinstance(prompt, str) or not isinstance(manner, str):
            raise HTTPException(422, "prompt and manner must be strings")
        profile = _profile_path()
        data = yaml.safe_load(profile.read_text(encoding="utf-8")) or {}
        data["prompt"] = prompt
        data["manner"] = manner
        profile.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False, width=100), encoding="utf-8")
        return _load()

    # Upstream's GET /{name:path} catch-all was registered at import, before ours;
    # move it to the end so /api/prompts wins (also avoids its 405 on POST).
    routes = app.router.routes
    for i, r in enumerate(routes):
        if getattr(r, "path", None) == "/{name:path}":
            routes.append(routes.pop(i))
            break


def main() -> None:
    ap = argparse.ArgumentParser(prog="rtchat-serve", description="Erina voice server (Jev-Interaction app, single persona).")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--preset", help="recommended | tested | default (overrides JEV_PRESET)")
    ap.add_argument("--home", help="working folder for .env, runs/ and profiles/ (default: here)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    if args.home:
        import os
        os.environ["JEV_HOME"] = str(pathlib.Path(args.home).resolve())
    if args.preset:
        import os
        os.environ["JEV_PRESET"] = args.preset

    _install_patches()
    from jev_interaction.server import app as _appmod

    _add_prompt_routes(_appmod.app)

    import uvicorn
    print(f"Erina (rtchat) on http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}")
    uvicorn.run(_appmod.app, host=args.host, port=args.port, log_level="warning" if args.quiet else "info")


if __name__ == "__main__":
    main()
