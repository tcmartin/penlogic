"""Facts: a self-contained factual question goes to the QA part (parts/qa: retrieval over Wikipedia, scored and
cited, with calibrated refusal). Used only for questions nothing else answered, and only when the question doesn't
lean on the conversation (names the user mentioned, 'my', attachments) or ask for more work on the answer."""
import re

from . import decide
from .read import MODIFY

ASK = re.compile(r"^\s*(?:who|what|which|where|when|how (?:many|much|long|tall|old|far|big)|in what|name the|tell me)\b|\?\s*$", re.I)
PERSONAL = re.compile(r"\b(?:i|me|my|mine|we|our|us|you|your|this|these|that one|it)\b", re.I)


def _text(m):
    c = m.get("content")
    if isinstance(c, list):
        return " ".join(p.get("text", "") for p in c if isinstance(p, dict))
    return c or ""


def self_contained(messages):
    last = messages[-1]
    if isinstance(last.get("content"), list) or any(isinstance(m.get("content"), list) for m in messages):
        return False
    q = _text(last)
    if len(q) > 200 or not ASK.search(q) or PERSONAL.search(q) or MODIFY.search(q) or re.search(r"\d", q):
        return False
    earlier = " ".join(_text(m) for m in messages[:-1] if m.get("role") == "user").lower()
    if earlier:
        words = {w.lower() for w in re.findall(r"\b[A-Z][a-z]+\b", q[1:])} | \
                {w for w in re.findall(r"[a-z]{4,}", q.lower()) if w not in {"what", "which", "where", "when", "does", "called", "many", "much"}}
        if any(re.search(r"\b" + re.escape(w) + r"\b", earlier) for w in words):
            return False
    return True


def answer(messages):
    """(reply, info) or None."""
    if not self_contained(messages):
        return None
    from ws import workers
    q = _text(messages[-1]).strip()
    r = workers.get("qa").call("answer", timeout=300, question=q)
    info = {"route": "core:facts", "evidence": {k: r.get(k) for k in ("refused", "confidence", "route", "why", "error")}}
    short = (r.get("short") or "").strip()
    if r.get("error") or r.get("refused") or not short or not decide.answer("facts:qa", 0.9):
        return None, info
    info["evidence"].update(pattern="facts:qa", answer=short)
    cites = [re.sub(r"\s*\(passage \d+\)", "", c) for c in r.get("citations") or []][:1]
    return short + "." + (f" (Source: {cites[0]}.)" if cites else ""), info
