"""Structure worker: nonneural-structure (tag structure-freeze-1, pinned in ws/ext/structure by ws/pin_ext.sh).
frames(text, main_only) -> predicate-argument frames with roles; canonical(text) -> each narrative sentence whose
one quantity one frame captures, reworded canonically ("Kim was handed 3 apples by Jo" -> "Jo gave 3 apples to Kim.").
Its own process: the models take ~420 MB."""
import json, os, sys, warnings
warnings.filterwarnings("ignore")
ROOT = os.environ.get("WS_STRUCT_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "ext", "structure")
if not os.path.exists(os.path.join(ROOT, "COMMIT")):
    ROOT = "/home/trevor/Projects/Research/nonneural-structure"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "downstream"))
from nnstruct import frames as _frames  # noqa: E402
from canon import canonical as _canonical  # noqa: E402


def _plain(x):
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return x if isinstance(x, (str, int, float, bool)) or x is None else str(x)


def main():
    commit = open(os.path.join(ROOT, "COMMIT")).read().strip()[:7] if os.path.exists(os.path.join(ROOT, "COMMIT")) else "live"
    print(json.dumps({"ready": True, "commit": commit}), flush=True)
    for line in sys.stdin:
        try:
            req = json.loads(line)
            m = req.pop("method")
            if m == "frames":
                out = {"frames": _plain(_frames(req["text"], main_only=req.get("main_only", False)))}
            elif m == "passage":
                try:
                    from nnstruct import passage_state
                except ImportError:
                    out = {"error": "no passage_state in this structure freeze"}
                else:
                    st = passage_state(req["text"])
                    q = st.get("question") or {}
                    a = q.get("answer")
                    out = {"answer": _plain(a) if a is not None else None, "asks": q.get("asks"),
                           "numbers_unused": (q.get("check") or {}).get("numbers_unused"),
                           "confidence": _plain(q.get("confidence")), "n_events": len(st.get("events") or [])}
            elif m == "canonical":
                r = _canonical(req["text"])
                out = {"text": r if isinstance(r, str) else (r[0] if r else None)}
            else:
                out = {"error": "unknown method"}
        except (Exception, MemoryError) as e:
            out = {"error": f"{type(e).__name__}: {e}"[:300]}
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
