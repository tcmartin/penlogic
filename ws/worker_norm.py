"""Paraphrase-normaliser worker: the shared normaliser being built by the maths agent in
penlogic-math/normalise/ (normalise(text, domain) -> (canonical text, confidence)), called read-only.

Until that module exists this worker answers {"text": None} and the workspace keeps its own reading.
A separate process because penlogic-math's module names clash with PenLogic's.
"""
import json, os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import partdirs as _parts  # noqa: E402  (ws/partdirs.py: live part folders in the unified tree)
ROOT = _parts.path("math")
sys.path.insert(0, ROOT)
try:
    os.chdir(ROOT)
    from normalise import normalise as _norm      # noqa: E402
    READY = True
except Exception:
    _norm, READY = None, False


def normalise(text, domain="chat"):
    if not READY:
        return {"text": None, "confidence": 0.0, "ready": False}
    r = _norm(text, domain)
    t, c = (r if isinstance(r, tuple) else (r, 1.0))
    return {"text": t, "confidence": float(c), "ready": True}


def main():
    print(json.dumps({"ready": True, "normaliser": READY}), flush=True)
    for line in sys.stdin:
        req = json.loads(line)
        try:
            req.pop("method")
            out = normalise(**req)
        except (Exception, MemoryError) as e:
            out = {"error": f"{type(e).__name__}: {e}"[:300]}
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
