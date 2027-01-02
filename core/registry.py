"""One operation registry (CORE.md 2.3): every typed operation the search engine can use, by source.

An operation is (name, input kind, fn, cost in the ICL composer's units). Sources: the ICL pools (base, mined
standard-library, grid primitives, the ARC part's transforms), the learner's library entries, and the chat-level
workspace operations (vision, QA, maths, code, words), which take whole phrases rather than values.
"""
import os, sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _icl():
    p = os.path.join(ROOT, "parts", "icl")
    if p not in sys.path:
        sys.path.insert(0, p)
    from icl import api
    return api


def value_ops():
    """name -> (kind, fn, cost) as the search engine sees them (ICL pools incl. ARC transforms)."""
    return dict(_icl().compose_solver(3, words=False, pool=True).ops)


def source(name):
    if name.startswith("arc:"):
        return "arc (arcsolve transforms)"
    if name.startswith("lib:") or name.startswith("L"):
        return "learner library"
    return "icl:" + name.split(":")[0]


def library_entries():
    from . import memory
    import json, glob
    d = os.path.join(memory.state_dir("learner"), "library")
    head = os.path.join(d, "HEAD")
    if not os.path.exists(head):
        return []
    vid = open(head).read().strip()
    try:
        v = json.load(open(os.path.join(d, "versions", vid + ".json")))
    except (OSError, ValueError):
        return []
    return v.get("active", [])


def workspace_ops():
    sys.path.insert(0, ROOT)
    from ws.core import OPS
    import ws.mods  # noqa: F401  (registers the operations)
    return OPS


def summary():
    lines = []
    try:
        ops = value_ops()
        by = Counter(source(n) for n in ops)
        kinds = Counter(k for k, _, _ in ops.values())
        lines.append(f"{len(ops)} value operations: " + ", ".join(f"{s} {c}" for s, c in by.most_common()))
        lines.append("by input kind: " + ", ".join(f"{k} {c}" for k, c in kinds.most_common()))
    except Exception as e:
        lines.append(f"value operations unavailable ({type(e).__name__})")
    lib = library_entries()
    lines.append(f"{len(lib)} learned library entries")
    try:
        w = workspace_ops()
        lines.append(f"{len(w)} workspace operations: " + ", ".join(sorted({o.module for o in w.values()})))
    except Exception as e:
        lines.append(f"workspace operations unavailable ({type(e).__name__})")
    return "\n".join(lines)
