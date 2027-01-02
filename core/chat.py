"""The core's door into chat: requests given by values go to the core; commands show and drive the learner.

    /sleep            consolidate what the learner has seen (its replay gate protects every domain)
    /library          what the learner has learned so far (version, entries, episodes)
    /episodes [n]     the last n chat episodes in the one memory
    /ops              the operation registry by source
"""
import json, re

from . import memory
from .read import read


def answer(text):
    """(reply, info) when the core answers the whole request, else None (chat carries on as before)."""
    task = read(text)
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
