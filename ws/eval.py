"""Score the workspace on the cross-module cases or the single-module regression checks.

    python3 ws/eval.py dev [--plain] [--only ID,ID] [-v]   dev split (develop on this one only)
    python3 ws/eval.py heldout [--plain]                    held-out split (score once, at the end)
    python3 ws/eval.py regress                               single-module checks

--plain uses the router without the learned table (cue words only). Strict scoring: a refusal
never passes. Results go to ws/results/<split>-<router>.jsonl.
"""
import json, os, re, sys, time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("PYTHONHASHSEED", "0")

from ws import cases  # noqa: E402
from ws.plan import answer, REFUSAL  # noqa: E402
from ws.core import Router  # noqa: E402


def match(text, expect):
    t = " ".join(text.lower().split())
    for e in expect:
        e = " ".join(str(e).lower().split())
        if re.search(r"(?<![\w.-])" + re.escape(e) + r"(?![\w-]|\.\d)", t):
            return True
    return False


def grade(c, text):
    if text == REFUSAL or re.search(r"can't answer|cannot answer|I don't know", text):
        return "refuse"
    return "pass" if match(text, c.expect) else "wrong"


def run_case(c, router, force=None):
    t0 = time.time()
    text, w = answer(c.text, c.image, c.audio, c.pre, router=router, force=force)
    return text, w, time.time() - t0


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    plain = "--plain" in sys.argv
    verbose = "-v" in sys.argv
    only = None
    if "--only" in sys.argv:
        only = set(sys.argv[sys.argv.index("--only") + 1].split(","))
    router = Router.load(learned=not plain)
    todo = [c for c in cases.split(split) if only is None or c.id in only]
    res, rows = Counter(), []
    for c in todo:
        if os.environ.get("WS_PROGRESS"):
            print("start", c.id, file=sys.stderr, flush=True)
        text, w, dt = run_case(c, router)
        g = grade(c, text)
        res[g] += 1
        rows.append({"id": c.id, "split": c.split, "mods": c.mods, "grade": g, "answer": text, "expect": c.expect,
                     "trace": [list(map(str, t)) for t in (w.trace if w else [])], "seconds": round(dt, 2)})
        if verbose or g != "pass":
            print(f"{g:6} {c.id:6} {text[:90]!r}  expect {c.expect}")
            if verbose:
                for t in (w.trace if w else []):
                    print("        ", t)
    name = f"{split}-{'plain' if plain else 'learned'}"
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    if only is None:
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{name}: {res['pass']}/{len(todo)} pass, {res['wrong']} wrong, {res['refuse']} refused")
    return rows


if __name__ == "__main__":
    main()
