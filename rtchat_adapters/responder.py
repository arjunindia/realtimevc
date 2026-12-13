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

import json
import os
import re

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

    async def lines(self, messages, max_tokens=160):
        body = {"model": self.model, "messages": _clean_history(list(messages)), "stream": True,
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
