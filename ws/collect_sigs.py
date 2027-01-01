"""Collect traces for a signature -> operation routing table (round seven).

For every development question, every clause the workspace read at clause level is recorded with the
operation that read it (or "refused"), the question's grade, and the clause's main frame from the
structure layer (event, predicate, role set). A table from frame signature to operation can then be
learned from the clauses of questions answered right, and tested on refused clauses with the same signature.

    python3 ws/collect_sigs.py [SPLITS]   -> ws/results/sig_traces.jsonl
"""
import json, os, sys
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("PYTHONHASHSEED", "0")
from ws import cases, workers  # noqa: E402
from ws.eval import grade  # noqa: E402
from ws.plan import answer  # noqa: E402

SPLITS = sys.argv[1] if len(sys.argv) > 1 else "dev,probes,heldout,heldout2,heldout3,heldout4,probes4,heldout5"
assert "heldout6" not in SPLITS


def sig(text):
    r = workers.get("struct").call("frames", timeout=60, text=text, main_only=True)
    f = r.get("frames")
    if not isinstance(f, dict):
        return None
    roles = sorted(f.get("roles", {}))
    wh = sorted(k for k, v in f.get("roles", {}).items() if isinstance(v, dict) and v.get("wh"))
    return {"event": f.get("event"), "pred": f.get("pred"), "roles": roles, "wh": wh, "voice": f.get("voice")}


with open(HERE / "results" / "sig_traces.jsonl", "w") as out:
    for sp in SPLITS.split(","):
        for c in cases.split(sp):
            text, w = answer(c.text, c.image, c.audio, c.pre)
            g = grade(c, text)
            if w is None:
                continue
            inner = []                               # operations the grammar called inside the clause (noun phrases)
            for t in w.trace:
                if t[0] == "np" and t[2] not in ("flow", None):
                    inner.append(t[2])
                if t[0] == "clause" or (t[0] == "fail" and str(t[1]).startswith("unresolved: ")):
                    clause = t[1] if t[0] == "clause" else t[1][len("unresolved: "):]
                    op = t[2] if t[0] == "clause" else "refused"
                    out.write(json.dumps({"split": sp, "id": c.id, "grade": g, "clause": clause, "op": op,
                                          "inner": sorted(set(inner)), "sig": sig(clause)}) + "\n")
                    inner = []
            out.flush()
print("done")
