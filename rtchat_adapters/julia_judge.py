"""Julia-1 as the judge (the `jev` node): local 144M decision model, CPU.

Jev-Interaction asks plain-language multiple-choice questions with a shared state
(`ask(questions, state) -> {name: {"choice", "probabilities"}}`). Julia-1's typed
interface (`predict(state=..., questions=...)`) takes exactly that shape, so the
mapping is direct. The engine is loaded once and shared by every call.
"""
from __future__ import annotations

import asyncio
import os
import re
import threading
from pathlib import Path

_ENGINE = None
_LOAD_LOCK = threading.Lock()

MAX_OPTIONS = 20          # Julia's native limit per question
MAX_OPTION_CHARS = 160    # Julia truncates each option at 48 tokens; clip at a word boundary first
DEFAULT_STATE_CHARS = 900   # cost is O(state) per question: keep the header and the latest turns, little else


def _clip(text, limit: int = MAX_OPTION_CHARS) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0]


def _load_engine(model_dir: Path, threads: int, max_length: int, head_length: int):
    global _ENGINE
    with _LOAD_LOCK:
        if _ENGINE is None:
            os.environ.setdefault("JULIA_CPU_THREADS", str(threads))
            from julia import load_model
            _ENGINE = load_model(str(model_dir), device="cpu", strict_encoding=True,
                                 max_length=max_length, head_length=head_length)
    return _ENGINE


def state_text(state, limit: int = DEFAULT_STATE_CHARS) -> str:
    """The call state as one text: Julia takes text (or JSON), and short input is fast input."""
    if isinstance(state, dict):
        parts = []
        for key, value in state.items():
            if value in (None, "", [], {}):
                continue
            label = key.replace("_", " ")
            parts.append(value if key == "call" and isinstance(value, str)
                         else f"{label[:1].upper()}{label[1:]}: {value}")
        text = "\n".join(str(p) for p in parts)
    elif isinstance(state, (list, tuple)):
        text = "\n".join(str(s) for s in state)
    else:
        text = str(state)
    if len(text) <= limit:
        return text
    head = min(450, limit // 2)             # who is on the call, the persona, the pace
    return text[:head] + "\n...\n" + text[-(limit - head):]   # then the most recent turns


_STOP_RE = re.compile(
    r"\b(stop|wait a minute|hold on|let me (talk|speak|finish)|i want to talk|"
    r"can we talk|listen to me|talk about something else)\b", re.I)
_HEARD_RE = re.compile(r'user is saying: "(.*?)"', re.S)


def _floor_override(state_text: str, answers: dict) -> dict:
    """Explicit interruptions must stop the line, whatever the 144M judge thinks.

    Julia regularly answers carry_on to a bare "no, no, stop" (measured in call logs);
    the hosted Jev does not. When the words over the line contain a clear stop /
    let-me-talk phrase, force yield. Only the heard portion is searched."""
    ans = answers.get("floor")
    if not ans or not isinstance(ans.get("probabilities"), dict):
        return answers
    heard = " ".join(_HEARD_RE.findall(state_text))
    if not heard:
        return answers
    force_yield = bool(_STOP_RE.search(heard))
    if not force_yield and len(heard.split()) >= 6 and ans.get("choice") == "finish_first":
        # The user is well into a sentence of their own and Julia would finish hers
        # first. On an early ask that answer does nothing (only yield stops the line),
        # so a long uninterrupted speech over her would play her whole queue out.
        force_yield = True
    if not force_yield:
        return answers
    probs = {k: min(v, 0.05) for k, v in ans["probabilities"].items()}
    probs["yield"] = 0.9
    tot = sum(probs.values()) or 1.0
    probs = {k: v / tot for k, v in probs.items()}
    answers = dict(answers)
    answers["floor"] = {**ans, "choice": "yield", "probabilities": probs, "max_probability": probs["yield"]}
    return answers


def _question(name: str, q: dict):
    """One Jev question as a Julia typed question, or None when Julia cannot take it."""
    if not isinstance(q, dict):
        return None
    instructions = q.get("instructions")
    kind = q.get("type") or "choice"
    criteria = q.get("criteria")
    if not isinstance(instructions, str) or not instructions.strip():
        return None
    if kind == "choice":
        if not isinstance(criteria, dict) or not (2 <= len(criteria) <= MAX_OPTIONS):
            return None
        if any(not isinstance(k, str) or not k or not str(v).strip() for k, v in criteria.items()):
            return None
        return {"type": "choice", "instructions": instructions, "criteria": {k: _clip(v) for k, v in criteria.items()}}
    if kind == "score" and isinstance(criteria, list) and 2 <= len(criteria) <= MAX_OPTIONS:
        return {"type": "score", "instructions": instructions, "criteria": list(criteria)}
    if kind == "noul":
        return {"type": "noul", "instructions": instructions,
                "criteria": criteria if isinstance(criteria, dict) else None}
    return None


_PACE_MERGED = "__pace__"


def _merge_pace_questions(questions: dict) -> tuple[dict, list[str]]:
    """Six pace fact-questions (one per pace, each in both orders) as one choice question.

    Pace adaptation matters for timing (patient waits longer, eager cuts in), but six
    questions on this CPU costs seconds. One choice question over the pace descriptions
    carries the same information; the per-pace yes/no answers are synthesized from it.
    Returns (questions, [pace names that had fact questions])."""
    facts = [k[5:] for k in questions if k.startswith("pace_") and not k.endswith("__r")]
    if not facts:
        return questions, []
    from jev_interaction.config import DEFAULT_PACES
    desc = {p.name: p.description for p in DEFAULT_PACES}
    names = [p.name for p in DEFAULT_PACES if p.name in facts or p.name not in facts]
    merged = {"type": "choice",
              "instructions": ("Which pace is this call in right now, or what has the user just asked for? "
                               "A pace is who holds the floor and how turns go, not the topic."),
              "criteria": {n: desc[n] for n in names if n in desc}}
    out = {k: q for k, q in questions.items() if not k.startswith("pace_")}
    out[_PACE_MERGED] = merged
    return out, facts


def _expand_pace_answers(answers: dict, facts: list[str]) -> dict:
    merged = answers.pop(_PACE_MERGED, None)
    if not merged:
        return answers
    probs = merged.get("probabilities") or {}
    for name in facts:
        p = float(probs.get(name, 0.0))
        yes = {"type": "choice", "choice": "yes" if p >= 0.5 else "no",
               "probabilities": {"yes": p, "no": 1.0 - p}}
        answers[f"pace_{name}"] = yes
        answers[f"pace_{name}__r"] = {"type": "choice", "choice": yes["choice"],
                                      "probabilities": dict(yes["probabilities"])}
    return answers


class JuliaJudge:
    def __init__(self, model_dir: str | None = None, threads: int | str | None = None,
                 max_length: int | str = 4096, head_length: int | str = 512,
                 state_chars: int | str = DEFAULT_STATE_CHARS):
        self.model_dir = Path(model_dir or os.getenv("JULIA_MODEL", "models/Julia-1"))
        self.threads = int(threads or os.getenv("JULIA_CPU_THREADS", "4"))
        self.max_length = int(max_length)
        self.head_length = int(head_length)
        self.state_chars = int(state_chars)
        self._lock = asyncio.Lock()

    async def ask(self, questions: dict, state) -> dict:
        engine = _ENGINE or await asyncio.to_thread(
            _load_engine, self.model_dir, self.threads, self.max_length, self.head_length)
        pace_facts: list[str] = []
        if not os.getenv("JULIA_FULL_QUESTIONS"):
            # The engine's turn request carries ~14 questions: six pace facts (each asked
            # in both orders) plus reversed twins of the rest. On this CPU that request
            # takes seconds and blocks the one-question floor ask behind it, which is how
            # barge-in dies. So: pace facts merged into one choice question (answers
            # synthesized back), reversed twins dropped (optional by design), and the
            # listen-in due/rule/hit/ask facts dropped (the sound model decides the
            # turn here). Kept: done, listen (backchannels), sparring/kind, merged pace.
            # JULIA_FULL_QUESTIONS=1 restores everything.
            questions, pace_facts = _merge_pace_questions(dict(questions or {}))
            questions = {k: q for k, q in questions.items() if not k.endswith("__r")}
            if "floor" not in questions and "done" in questions:
                keep = {"done", "listen", "sparring", "kind", _PACE_MERGED}
                questions = {k: q for k, q in questions.items() if k in keep}
        qs = {name: jq for name, q in (questions or {}).items() if (jq := _question(name, q)) is not None}
        if not qs:
            return {}
        text = state_text(state, self.state_chars)
        # No lock of ours: FastEngine.logits serializes internally with its own RLock.
        out = await asyncio.to_thread(engine.predict, state=text, questions=qs)
        return _floor_override(text, _expand_pace_answers(out.get("answers", {}), pace_facts))

    async def aclose(self) -> None:
        return None

    def warm(self) -> None:
        """Load the engine now (background thread at server start), so the first decision is not the load."""
        _load_engine(self.model_dir, self.threads, self.max_length, self.head_length)


def make_judge(model_dir=None, threads=None, **_) -> JuliaJudge:
    return JuliaJudge(model_dir=model_dir, threads=threads)
