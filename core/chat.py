"""The core's door into chat: requests given by values go to the core; commands show and drive the learner.

    /sleep            consolidate what the learner has seen (its replay gate protects every domain)
    /library          what the learner has learned so far (version, entries, episodes)
    /episodes [n]     the last n chat episodes in the one memory
    /ops              the operation registry by source
"""
import json, re

from . import memory
from .read import read, words_of as _words


def answer(text):
    """(reply, info) when the core answers the whole request, else None (chat carries on as before)."""
    task = read(text)
    if task is not None and not task.safe and task.kind in ("examples", "grid"):
        try:                      # every request with examples reaches the learner's store, even when others answer it
            from . import learner
            learner.note(task.examples, task.query, text=_words(task.rest))
        except Exception:
            pass
    if task is None or not task.safe:
        return None
    from .engine import solve
    out = solve(task)
    info = {"route": "core:" + out["route"], "task": task.kind, "form": task.form, "evidence": out["evidence"]}
    if out["reply"] is None:
        return None, info
    return out["reply"], info


def command(text):
    t = text.strip()
    if not re.match(r"^/(?:sleep|library|episodes|ops)\b", t):
        return None
    from . import learner
    if t.startswith("/sleep"):
        r = learner.sleep(commit=True)
        if r.get("error"):
            return f"Sleep didn't finish: {r['error']}"
        lib = r.get("library") or {}
        return (f"Slept {r.get('seconds', 0):.0f} s. Library {r.get('from')} -> {r.get('to')}"
                + (" (committed)" if r.get("committed") else " (nothing passed the replay gate)")
                + (f"; {json.dumps(lib)[:300]}" if lib else "") + ".")
    if t.startswith("/library"):
        v = learner.version()
        if v.get("error"):
            return f"The learner isn't available: {v['error']}"
        return (f"Learner version {v.get('version')}: {v.get('active')} library entries, "
                f"{v.get('episodes')} stored episodes.")
    if t.startswith("/episodes"):
        m = re.search(r"\d+", t)
        rows = memory.log().rows()[-(int(m.group()) if m else 5):]
        return "\n".join(f"{r.get('route', '?')}: {str(r.get('text', ''))[:60]!r} -> {str(r.get('reply', ''))[:60]!r}"
                         for r in rows) or "No episodes yet."
    if t.startswith("/ops"):
        from . import registry
        return registry.summary()
    return None


YES = re.compile(r"^\s*(?:yes|yep|yeah|correct|right|that'?s (?:right|correct)|exactly|good|perfect|nice)\b[\s!.]*$", re.I)
NO = re.compile(r"^\s*(?:no|nope|wrong|incorrect|that'?s (?:wrong|not right|incorrect))\b[\s,!.:;-]*(?:(?:it'?s|it is|the answer is|should be|it should be|answer:)\s*(?P<v>.+?))?[\s.!]*$", re.I)


def feedback(messages):
    """'That's right' / 'no, it's X' after the core answered a task given by examples: a labelled episode for the
    learner. It doesn't change any answer now; the next sleep decides, under the same replay gate as everything else."""
    if len(messages) < 3 or messages[-2].get("role") != "assistant" or messages[-3].get("role") != "user":
        return None
    text = messages[-1].get("content")
    if not isinstance(text, str):
        return None
    yes, no = YES.match(text), NO.match(text)
    if not (yes or no):
        return None
    prev = messages[-3].get("content")
    task = read(prev) if isinstance(prev, str) else None
    if task is None or task.kind != "examples":
        return None
    from . import learner
    from .read import _lit, literals
    if yes:
        label = _value(messages[-2].get("content", ""), task.query)
    else:
        v = no.group("v")
        if not v:
            return "Thanks. What should the answer be? (Say \"no, it's ...\" and I'll keep it for the next sleep.)"
        label = _value(v, task.query)
    if label is None:
        return None
    r = learner.teach(task.examples, task.query, label)
    memory.record(role="feedback", text=text, reply=str(label), route="core:feedback", label=label,
                  examples=task.examples, query=task.query)
    if r.get("error"):
        return f"I couldn't store that: {r['error']}"
    return ("Noted: " + str(label) + " is the answer there. I'll learn from it at the next sleep, "
            "and only if it doesn't break anything I already get right.")


def _value(s, like):
    from .read import _lit, literals
    s = s.strip().rstrip(".")
    if isinstance(like, list):
        lit = literals(s)
        return lit[0][2] if lit else None
    v = _lit(s)
    if v is None and isinstance(like, str):
        v = s.strip("'\"") if re.fullmatch(r"[\w'\- ]{1,40}", s) else None
    if isinstance(like, (int, float)) and isinstance(v, str):
        return None
    return v
