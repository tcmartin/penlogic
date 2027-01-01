"""ICL worker: nonneural-icl's stable API (icl.api, version 1.x), called read-only.

In-context learning as a first-class path (LLM-MECHANISMS.md, mechanism 5): recognise a known operation,
compose known operations by dynamic programming over value tuples, or fit a step, chosen by leave-one-out
on the request's own examples. Runs in its own process because it loads word tables (~1 minute on the
first word task) and so a slow search can be killed.
"""
import json, os, subprocess, sys, warnings
warnings.filterwarnings("ignore")
LIVE = "/home/trevor/Projects/Research/nonneural-icl"
PINNED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "icl-pinned")   # tag icl-freeze-1 (ws/pin_icl.sh)
ICL = PINNED if os.path.exists(os.path.join(PINNED, "COMMIT")) else LIVE
sys.path.insert(0, ICL)
os.chdir(ICL)

from icl import api  # noqa: E402

if ICL == PINNED:
    COMMIT = open(os.path.join(PINNED, "COMMIT")).read().strip()[:7] + " (icl-freeze-1)"
else:
    COMMIT = subprocess.run(["git", "-C", ICL, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()


def _plain(v):
    if isinstance(v, tuple):
        return [_plain(x) for x in v]
    if isinstance(v, list):
        return [_plain(x) for x in v]
    if hasattr(v, "item"):
        return v.item()
    return v


def solve(examples, query, depth=2):
    ex = [(_in(x), _in(y)) for x, y in examples]
    a = api.solve(ex, _in(query), depth=depth)
    return {"answer": _plain(a.answer), "confidence": float(a.confidence or 0), "refused": bool(a.refused),
            "kind": a.kind, "program": str(a.program), "loo": _plain(a.loo)}


def next_term(seq):
    r = api.predict_next(list(seq))
    return {"answer": _plain(r.answer), "confidence": float(r.confidence or 0), "refused": bool(r.refused),
            "program": str(r.method)}


def _in(v):
    return v


def main():
    print(json.dumps({"ready": True, "api": api.API_VERSION, "commit": COMMIT}), flush=True)
    for line in sys.stdin:
        req = json.loads(line)
        try:
            m = req.pop("method")
            out = {"solve": solve, "next": next_term}[m](**req)
        except (Exception, MemoryError) as e:
            out = {"error": f"{type(e).__name__}: {e}"[:300]}
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
