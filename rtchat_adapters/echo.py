"""What the agent just said, for echo suppression in the recognizer.

When the agent's voice plays through speakers, the microphone hears it again and
the ASR dutifully transcribes Erina talking to herself. The session has its own
exact-substring echo check, but ASR re-hearing a line through a room mangles words,
so exact matches miss. This registry remembers every line the TTS rendered (text
and its playback window); the recognizer drops segments that fuzzily match a line
inside its window. Genuine barge-in speech differs from the agent's words and passes.
"""
from __future__ import annotations

import re
import time

_SPOKEN: list[tuple[float, float, frozenset, str]] = []
_WORD = re.compile(r"[a-z0-9']+")


def _tokens(text: str) -> frozenset:
    return frozenset(_WORD.findall(text.lower()))


def register_spoken(text: str, duration_s: float, tail_s: float = 4.0) -> None:
    now = time.monotonic()
    _SPOKEN[:] = [w for w in _SPOKEN if w[1] > now - 5]
    _SPOKEN.append((now - 1.0, now + duration_s + tail_s, _tokens(text), text))


def in_spoken_window(now: float | None = None) -> bool:
    at = time.monotonic() if now is None else now
    return any(start <= at <= end for start, end, _, _ in list(_SPOKEN))


# Short generic phrases a greedy decoder hallucinates from echo/noise during pauses
# in the agent's voice ("Thank you." appearing again and again when the user never
# said it). Genuine backchannels during playback are suppressed too: the floor judge
# would only carry on for them anyway. Outside playback they pass normally.
_GENERIC = {"thank you", "thanks", "yeah", "yep", "hmm", "okay", "ok", "hey", "hello",
            "uh", "mm", "mm hmm", "yes", "no", "wow", "oh"}


def is_generic_suspect(text: str) -> bool:
    norm = " ".join(_WORD.findall(text.lower()))
    return norm in _GENERIC


def is_echo(segment_text: str, final: bool = True, now: float | None = None) -> bool:
    """True when `segment_text` looks like the agent's own line coming back through the mic."""
    toks = _tokens(segment_text)
    if not toks:
        return False
    at = time.monotonic() if now is None else now
    for start, end, spoken, _ in list(_SPOKEN):
        if not (start <= at <= end):
            continue
        if not final and len(toks) >= 3 and toks <= spoken:      # a partial that is a piece of her line
            return True
        if len(toks) >= 3 and len(toks & spoken) / len(toks) >= 0.55:
            return True
    return False
