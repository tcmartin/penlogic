"""Recall from the conversation through language frames (parts/structure): the shared working memory for words.

Every statement the user made is read into predicate-argument frames (who did what, where, to whom). A wh-question
is read the same way; it is answered from a stored frame with the same predicate whose other roles name the same
things, by giving the stored filler of the role the question asks for. One distinct filler, or no answer.
"""
import re

from . import decide

_CACHE = {}


def _frames(text):
    if text not in _CACHE:
        from ws import workers
        r = workers.get("struct").call("frames", timeout=120, text=text)
        _CACHE[text] = r.get("frames") or []
    return _CACHE[text]


def _text(m):
    c = m.get("content")
    return c if isinstance(c, str) else ""


def _head(r):
    return (r or {}).get("head", "").lower()


def _surface(r):
    """The words the user used for a role filler, without articles and possessives (tacos, not taco)."""
    t = re.sub(r"^(?:the|a|an|my|our|your|his|her|their|some)\s+", "", (r.get("text") or "").strip(), flags=re.I)
    return t if 0 < len(t.split()) <= 3 else r.get("head")


def answer(messages):
    q = _text(messages[-1])
    earlier = [_text(m) for m in messages[:-1] if m.get("role") == "user" and _text(m) and "?" not in _text(m)]
    if not earlier or not re.match(r"\s*(?:who|what|which|where|when)\b", q, re.I) or len(q) > 160:
        return None
    qf = [f for f in _frames(q) if f.get("asks")]
    if not qf:
        return None
    f = qf[0]
    asked = f["asks"].get("role")
    known = {k: _head(v) for k, v in (f.get("roles") or {}).items() if k != asked and not v.get("wh")
             and v.get("upos") in ("PROPN", "NOUN") and _head(v)}
    if not asked or not known or not f.get("pred") or f.get("pred") == "be":
        return None
    found = set()
    for t in earlier:
        for s in _frames(t):
            if s.get("pred") != f.get("pred") or s.get("neg"):
                continue
            roles = s.get("roles") or {}
            if asked not in roles or any(_head(roles.get(k)) != v for k, v in known.items()):
                continue
            found.add(_surface(roles[asked]))
    info = {"route": "core:recall", "evidence": {"pred": f.get("pred"), "asked": asked, "known": known, "found": sorted(found)}}
    if len(found) != 1 or not decide.answer("recall:frame", 0.8):
        return None, info
    info["evidence"]["pattern"] = "recall:frame"
    return next(iter(found)) + ".", info
