"""A responder that keeps the 1.7B's reasoning out of the spoken lines.

The engine's OpenAI-compatible responder is fine for big hosted models, but this 1.7B
has two failure modes on it:

1. Its 400-fallback drops `LLM_EXTRA_BODY` (which carries `enable_thinking: false`)
   for the rest of the call, after which the model thinks before every line and the
   160-token budget is spent on reasoning: "the model wrote nothing".
2. With thinking off there is no scratchpad, so for the engine's meta events
   ("they trailed off", "you were cut off there; they did not hear: ...", listening
   sounds) the model sometimes reasons in the answer channel itself: lines like
   "Okay, so the user just said ..." or "[thinking] Oh man, they probably ..." reach TTS.

So this responder always sends thinking off, strips any <think> spans from the
content stream, sanitizes the history it is given, and drops lines that are plainly
reasoning about the conversation rather than Erina speaking. A dropped generation
yields nothing, which makes the session ask once more: a second sample is usually clean.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import threading
import time

import httpx

_THINK_OPEN = re.compile(r"<(think|thinking|reasoning|reflection)\b[^>]*>|<\|channel>\s*(thought|thinking|reasoning)", re.I)
_THINK_CLOSE = re.compile(r"</(think|thinking|reasoning|reflection)\s*>|<channel\|>", re.I)
_MARKERS = re.compile(r"<\|[^>]*\|>")  # stray special tokens (turn/channel markers): never spoken
_SENTENCE = re.compile(r"[.!?]+[\"')\]]*[ \t]+(?=[A-Z0-9\"“])")

# Lines that narrate the call instead of speaking in it. In-character Erina says "you",
# almost never "the user", so third-person references are a safe tell.
_META = [
    re.compile(r"\bthe user\b", re.I),
    re.compile(r"^\s*(they|he|she)\s+(just\s+)?(said|responded|replied|asked)\b", re.I),
    re.compile(r"\b(got|was|getting)\s+cut\s+off\b", re.I),
    re.compile(r"\bpick\s+up\s+where\s+i\s+left\s+off\b", re.I),
    re.compile(r"\bkeep\s+the\s+conversation\s+(flowing|going)\b", re.I),
    re.compile(r"\[thinking\]", re.I),
]

_ANTI_META = (
    "\n\nNever narrate or explain the conversation, the bracketed notes in the messages, "
    "or your own reasoning: only ever say what Erina would say out loud to the person on "
    "the line. If a note says you were cut off or trailed off, simply carry on naturally "
    "without mentioning it."
)


# Grounding events for the decision panel (polled via /api/grounding).
_GROUNDING_EVENTS: list[dict] = []
_GROUNDING_LOCK = threading.Lock()
_GROUNDING_SEQ = 0


def _record_grounding(query: str, score: float, fact: str) -> None:
    global _GROUNDING_SEQ
    with _GROUNDING_LOCK:
        _GROUNDING_SEQ += 1
        _GROUNDING_EVENTS.append({"i": _GROUNDING_SEQ, "at": time.strftime("%H:%M:%S"),
                                  "query": query[:200], "judge": round(score, 3), "fact": fact[:300]})
        del _GROUNDING_EVENTS[:-100]


def recent_grounding(since: int) -> tuple[list[dict], int]:
    with _GROUNDING_LOCK:
        events = [dict(e) for e in _GROUNDING_EVENTS if e["i"] > since]
        nxt = _GROUNDING_EVENTS[-1]["i"] if _GROUNDING_EVENTS else since
    return events, nxt


def strip_think_spans(text: str) -> str:
    """Remove every <think>...</think> span (and a dangling opener's tail) from text."""
    text = _THINK_OPEN.sub("\x00", text)
    parts = text.split("\x00")
    if len(parts) == 1:
        return _THINK_CLOSE.sub("", text)
    out = [parts[0]]
    for part in parts[1:]:
        m = _THINK_CLOSE.search(part)
        out.append(part[m.end():] if m else "")
    return _THINK_CLOSE.sub("", "".join(out))


def is_meta(line: str) -> bool:
    return any(p.search(line) for p in _META)


def _clean_history(messages: list[dict]) -> list[dict]:
    out = []
    for m in messages:
        m = dict(m)
        if isinstance(m.get("content"), str):
            m["content"] = strip_think_spans(m["content"])
            if m["role"] == "assistant" and "</think>" in m["content"]:
                m["content"] = m["content"].rsplit("</think>", 1)[-1].strip()
        out.append(m)
    if out and out[0].get("role") == "system" and _ANTI_META.strip() not in out[0].get("content", ""):
        out[0]["content"] = out[0]["content"].rstrip() + _ANTI_META
    return out


class CleanResponder:
    def __init__(self, base_url: str | None = None, api_key: str | None = None, model: str | None = None,
                 temperature: float | None = None):
        self.base_url = (base_url or os.getenv("LLM_BASE_URL", "")).rstrip("/")
        self.key = api_key or os.getenv("LLM_API_KEY", "")
        self.model = model or os.getenv("LLM_MODEL", "")
        if not self.base_url or not self.model:
            raise ValueError("set LLM_BASE_URL and LLM_MODEL (any OpenAI-compatible endpoint and one of its models)")
        self.temperature = temperature if temperature is not None else float(os.getenv("LLM_TEMPERATURE", "0.7"))
        extra = json.loads(os.getenv("LLM_EXTRA_BODY", "") or "{}")
        from urllib.parse import urlparse

        host = (urlparse(self.base_url).hostname or "").lower()
        if host in ("localhost", "127.0.0.1", "::1", "0.0.0.0"):
            kwargs = dict(extra.get("chat_template_kwargs") or {})
            kwargs["enable_thinking"] = False      # forced: local LFM reasoning only ever leaks or stalls
            extra = {**extra, "chat_template_kwargs": kwargs}
        else:
            extra.pop("chat_template_kwargs", None)  # cloud APIs reject unknown params
        self.extra = extra
        self.judge_url = (os.getenv("JEV_URL") or "").strip() or None  # local GGUF judge (grounding confirm)

    # Rare-case grounding: only when the user's turn hints at current/specific
    # facts AND the judge confirms external info is needed. See lines().
    _GROUND_HINT = re.compile(
        r"\b(latest|current|currently|today|tonight|news|weather|forecast|score|won|winner|price|"
        r"stock|election|president|prime minister|release date|when is|how much|temperature|"
        r"rain|snow|happened|breaking)\b", re.I)

    async def _judge_needs_fact(self, state: str) -> float:
        """Judge probability that external facts are needed (0.0 unavailable/failed)."""
        if not self.judge_url:
            return 0.0
        try:
            async with httpx.AsyncClient(timeout=10) as http:
                r = await http.post(self.judge_url, headers={"Authorization": "Bearer local"}, json={
                    "model": "judge", "state": state,
                    "questions": {"need_fact": {"type": "noul", "instructions":
                        "Is this question about something that happened very recently or is true only "
                        "right now, such that the answer cannot be known from general training knowledge?"}}})
                r.raise_for_status()
                p = float((r.json().get("answers") or {}).get("need_fact", {}).get("noul", 0) or 0)
            return p
        except Exception:  # noqa: BLE001 - grounding is best-effort, never block a reply
            return 0.0

    _QUERY_STOP = {
        "what", "what's", "who", "whom", "when", "where", "why", "how", "is", "are", "was", "were",
        "did", "do", "does", "tell", "me", "about", "the", "a", "an", "new", "latest", "current",
        "currently", "today", "tonight", "recent", "recently", "happened", "happening", "won",
        "winner", "news",
    }

    @classmethod
    def _clean_query(cls, text: str) -> tuple[str, list[str]]:
        """Strip question scaffolding so search hits the entity, not the phrasing
        ('what's the new news about Linkin Park' -> 'Linkin Park')."""
        words = re.findall(r"[A-Za-z][A-Za-z0-9']*|\d+", text)
        kept = [w for w in words if w.lower() not in cls._QUERY_STOP]
        cleaned = " ".join(kept) or text.strip()
        entities = [w.lower() for w in kept if len(w) >= 4 or any(c.isdigit() for c in w) or w.isupper()]
        return cleaned, entities

    @staticmethod
    def _lookup_fact(query: str) -> str | None:
        """No-key lookups on the cleaned query: DuckDuckGo Lite snippets, then
        Wikipedia, then DDG instant. A result is used only if it mentions a
        salient entity from the question (no generic hits like 'News')."""
        import html as html_mod
        import urllib.parse
        from datetime import date

        cleaned, entities = CleanResponder._clean_query(query)

        def relevant(text: str) -> bool:
            low = text.lower()
            return not entities or any(e in low for e in entities)

        headers = {"User-Agent": "rtchat-grounding/1.0 (local voice chat; github.com/arjunindia/realtimevc)"}
        recency = bool(re.search(r"\b(latest|current|today|tonight|news)\b", query, re.I))
        try:  # 1) DuckDuckGo Lite snippets (best for news/latest)
            queries = []
            if re.search(r"\b(won|winner|win|wins)\b", query, re.I):
                queries.append(cleaned + f" winner {date.today().year}")
            if recency:
                queries.append(cleaned + f" {date.today().year}")
            queries.append(cleaned)
            first_relevant = None
            for qtext in dict.fromkeys(queries):
                with httpx.Client(timeout=8, headers=headers) as client:
                    html = client.get(f"https://lite.duckduckgo.com/lite/?q={urllib.parse.quote(qtext)}").text
                for snip in re.findall(r"class=['\"]result-snippet['\"]>(.*?)</td>", html, re.S)[:10]:
                    text = " ".join(html_mod.unescape(re.sub(r"<[^>]+>", " ", snip)).split())
                    if text and relevant(text):
                        if first_relevant is None:
                            first_relevant = text
                        if re.search(r"\b(won|winner|victory|defeated|claimed|champion|first place|finished first)\b", text, re.I):
                            return text[:700]
            if first_relevant:
                return first_relevant[:700]
        except Exception:  # noqa: BLE001
            pass
        try:  # 2) Wikipedia top hits for the cleaned entity query
            q = urllib.parse.quote(cleaned)
            with httpx.Client(timeout=8, headers=headers) as client:
                r = client.get("https://en.wikipedia.org/w/api.php?action=query&generator=search"
                               f"&gsrsearch={q}&gsrlimit=3&prop=extracts&explaintext=1&exintro=1&format=json")
                pages = ((r.json().get("query") or {}).get("pages") or {}).values()
                for page in sorted(pages, key=lambda p: p.get("index", 99)):
                    text = ((page.get("title") or "") + ". " + (page.get("extract") or "")).strip()
                    if relevant(text):
                        return text[:700]
        except Exception:  # noqa: BLE001
            pass
        try:  # 3) DuckDuckGo instant answer
            q = urllib.parse.quote(cleaned)
            with httpx.Client(timeout=8, headers=headers) as client:
                d = client.get(f"https://api.duckduckgo.com/?q={q}&format=json&no_html=1").json()
                text = (d.get("AbstractText") or d.get("Answer") or "").strip()
                if text and relevant(text):
                    return text[:700]
        except Exception:  # noqa: BLE001
            pass
        return None

    async def lines(self, messages, max_tokens=160):
        cleaned = _clean_history(list(messages))
        if os.getenv("GROUNDING", "1") != "0":
            last_user = next((m["content"] for m in reversed(cleaned)
                              if m.get("role") == "user" and isinstance(m.get("content"), str)), "")
            if last_user and self._GROUND_HINT.search(last_user):
                state = "\n".join(str(m.get("content", "")) for m in cleaned[-4:])[-900:]  # tail: keep the latest turn
                score = await self._judge_needs_fact(state)
                if score >= float(os.getenv("GROUNDING_THRESHOLD", "0.55")):
                    fact = await asyncio.to_thread(self._lookup_fact, last_user)
                    if fact:
                        print(f"[grounding] {last_user!r} -> {fact[:70]}...", flush=True)
                        _record_grounding(last_user, score, fact)
                        cleaned.append({"role": "system", "content":
                            "[Fact just looked up for this reply — weave it in naturally only if "
                            f"relevant; never mention searching, sources, or being an AI: {fact}]"})
        body = {"model": self.model, "messages": cleaned, "stream": True,
                "max_tokens": max_tokens, "temperature": self.temperature, **self.extra}
        buf = ""
        in_think = False
        yielded = 0
        # Cap each generation at a few sentences: this 1.7B writes 30-40 s paragraphs
        # when asked for a line or two, and a paragraph the user cannot interrupt
        # feels like yapping. Two sentences per turn; the session re-asks via the
        # quiet decision if the user stays silent. 0 = unlimited.
        cap = int(os.getenv("RTCAST_MAX_SENTENCES_PER_TURN", "2"))

        def take(upto: int):
            nonlocal buf, in_think
            if upto <= 0:            # buffer starts with "\n": consume it or loop forever
                buf = buf[1:]
                return None
            raw, buf = buf[:upto], buf[upto:]
            line, in_think = self._line(raw, in_think)
            return line.strip() if line.strip() and not is_meta(line) else None

        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        async with httpx.AsyncClient(timeout=30) as http:
            async with http.stream("POST", f"{self.base_url}/chat/completions",
                                   headers=headers, json=body) as r:
                r.raise_for_status()
                async for raw in r.aiter_lines():
                    if not raw.startswith("data: ") or raw == "data: [DONE]":
                        continue
                    choices = json.loads(raw[6:]).get("choices") or []
                    delta = (choices[0].get("delta") or {}).get("content") or "" if choices else ""
                    buf += delta
                    # Yield complete sentences as they land, not whole paragraphs: shorter
                    # lines are what make an interruption feel immediate (finish_first
                    # only has to finish the current sentence, and the queue behind it is
                    # dropped). A sentence is released once content follows its terminator.
                    while True:
                        nl = buf.find("\n")
                        m = _SENTENCE.search(buf)
                        if nl != -1 and (m is None or nl < m.start()):
                            line = take(nl)
                        elif m is not None:
                            line = take(m.end())
                        else:
                            break
                        if line:
                            yield line
                            yielded += 1
                            if cap and yielded >= cap:
                                return
        while buf.strip():
            line = take(len(buf))
            if line:
                yield line
                yielded += 1
                if cap and yielded >= cap:
                    return
            else:
                break

    @staticmethod
    def _line(line: str, in_think: bool) -> tuple[str, bool]:
        """One completed line with think spans removed; carries an open span to the next line."""
        if in_think:
            m = _THINK_CLOSE.search(line)
            if not m:
                return "", True
            line, in_think = line[m.end():], False
        cleaned = strip_think_spans(line)
        if _THINK_OPEN.search(line) and not _THINK_CLOSE.search(line):
            in_think = True
        return _MARKERS.sub("", cleaned), in_think


def make_clean_responder(**options) -> CleanResponder:
    return CleanResponder(**options)
