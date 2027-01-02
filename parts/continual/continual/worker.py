"""Drop-in worker for the shared workspace (same JSON-lines protocol as penlogic workspace ws/worker_icl.py).

    python -m continual.worker WORKDIR [--mode library] [--readonly]

Requests (one JSON object per line on stdin, one reply per line on stdout):
  {"method": "solve", "examples": [[x, y], ...], "query": q, "domain": d?}   answer + store the episode
  {"method": "next", "seq": [...]}                                          icl predict_next (not stored)
  {"method": "episode", "examples": [...], "query": q, "answer": a, "domain": d?}
        a request the workspace answered some other way and *knows* is right (a tool result, a confirmed
        answer): stored as a labelled episode and as a dev item, so consolidation must keep it right
  {"method": "guard", "examples": [...], "query": q, "answer": a, "set": "golden"|"calibration"}
        a protected item: stored as a dev item in domain "guard:<set>"; no consolidation may lose it or turn it wrong
  {"method": "sleep", "commit": false}   offline consolidation between sessions; with commit false the gated
        candidate is saved and returned as "candidate" so the workspace can run golden.py against it first
  {"method": "commit", "vid": "..."}     make that candidate live
  {"method": "version"}                  the live version and library size
--readonly serves the live version without storing anything (for golden runs against a candidate, pass
--version VID).
"""
import json
import sys


def _plain(v):
    if isinstance(v, (tuple, list)):
        return [_plain(x) for x in v]
    if hasattr(v, "item"):
        return v.item()
    return v


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("workdir")
    ap.add_argument("--mode", default="library")
    ap.add_argument("--readonly", action="store_true")
    ap.add_argument("--version", default=None)
    a = ap.parse_args()
    from .api import ContinualSystem
    from .engine import icl_api
    S = ContinualSystem(a.workdir, mode=a.mode)
    if a.version:
        S.version = S.lib.load_version(a.version)
    print(json.dumps({"ready": True, "api": icl_api.API_VERSION, "version": S.version.vid, "mode": a.mode}), flush=True)
    for line in sys.stdin:
        req = json.loads(line)
        try:
            m = req.pop("method")
            if m == "solve":
                ex = [tuple(p) for p in req["examples"]]
                ans = S.solve(ex, req["query"], domain=req.get("domain")) if a.readonly else \
                    S.observe(ex, req["query"], domain=req.get("domain"), source="stream", text=req.get("text"))
                out = {"answer": _plain(ans.answer), "confidence": float(ans.confidence or 0), "refused": bool(ans.refused),
                       "kind": ans.kind, "program": str(ans.program), "loo": _plain(ans.loo), "version": S.version.vid,
                       "alts": [[str(c[0]), float(c[1] or 0), _plain(c[2]), _plain(c[3])]
                                for c in (getattr(ans, "candidates", None) or [])[:6] if len(c) >= 4]}
            elif m == "next":
                r = icl_api.predict_next(list(req["seq"]))
                out = {"answer": _plain(r.answer), "confidence": float(r.confidence or 0), "refused": bool(r.refused),
                       "program": str(r.method)}
            elif m == "note":
                # unified tree: a request with examples that another route handled (or nobody answered), kept as an
                # unanswered episode so sleep can work on it; nothing is solved now
                if not a.readonly:
                    S.store.add([tuple(p) for p in req["examples"]], req["query"], None, domain=req.get("domain"),
                                source="stream", stage=S.stage, lib_version=S.version.vid, text=req.get("text"))
                out = {"stored": not a.readonly}
            elif m == "episode":
                ex = [tuple(p) for p in req["examples"]]
                S.add_dev(ex, req["query"], req["answer"], domain=req.get("domain"))
                S.observe(ex, req["query"], domain=req.get("domain"), source="stream")
                out = {"stored": True}
            elif m == "guard":
                S.add_dev([tuple(p) for p in req["examples"]], req["query"], req["answer"], domain="guard:" + req.get("set", "golden"))
                out = {"stored": True}
            elif m == "sleep":
                rep = S.sleep(commit=req.get("commit", False))
                out = {k: rep.get(k) for k in ("committed", "candidate", "from", "to", "seconds", "library")}
            elif m == "commit":
                S.commit(req["vid"])
                out = {"version": S.version.vid}
            elif m == "version":
                out = {"version": S.version.vid, "active": len(S.version.active), "episodes": len(S.store)}
            else:
                out = {"error": "unknown method " + m}
        except (Exception, MemoryError) as e:
            out = {"error": f"{type(e).__name__}: {e}"[:300]}
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
