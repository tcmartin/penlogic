"""Score every development split in one process, for measuring a piece with and without it.

    python3 ws/evalall.py TAG [--splits dev,probes,heldout,heldout2,heldout3,regress] [--plain]

Pieces are switched off with environment variables (see ws/settings.py), e.g.
    WS_OFF=board,chart,settle,icl,td python3 ws/evalall.py base
Writes ws/results/ablate/TAG-SPLIT.jsonl and appends a line to ws/results/ablate/summary.jsonl.
Held-out set 4 is never scored here: it is scored once, at the freeze, with ws/eval.py heldout4.
"""
import json, os, sys, time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("PYTHONHASHSEED", "0")

from ws import cases  # noqa: E402
from ws.eval import grade, run_case  # noqa: E402
from ws.core import Router  # noqa: E402

DEV_SPLITS = "dev,probes,heldout,heldout2,heldout3,heldout4,probes4,heldout5,heldout6,regress"


def main():
    tag = sys.argv[1]
    splits = DEV_SPLITS
    if "--splits" in sys.argv:
        splits = sys.argv[sys.argv.index("--splits") + 1]
    assert "wsblind10" not in splits, "ws-blind-10 is scored once per system, at the freeze"
    router = Router.load(learned="--plain" not in sys.argv)
    out = HERE / "results" / "ablate"
    out.mkdir(parents=True, exist_ok=True)
    summary = {"tag": tag, "off": os.environ.get("WS_OFF", ""), "time": time.strftime("%H:%M")}
    calls = Counter()
    for split in splits.split(","):
        res, rows, t0 = Counter(), [], time.time()
        for c in cases.split(split):
            text, w, dt = run_case(c, router)
            g = grade(c, text)
            res[g] += 1
            st = getattr(w, "stats", {}) if w else {}
            for k, v in st.items():
                calls[k] += v
            raw = getattr(w, "withheld", None) if w else None
            rows.append({"id": c.id, "grade": g, "grade_raw": grade(c, raw) if raw else g,
                         "answer": text, "expect": c.expect, "seconds": round(dt, 2),
                         "trace": [list(map(str, t)) for t in (w.trace if w else [])][-12:], "stats": st})
        (out / f"{tag}-{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        summary[split] = [res["pass"], res["wrong"], res["refuse"], round(time.time() - t0)]
        print(f"{tag} {split}: {res['pass']}/{len(rows)} pass, {res['wrong']} wrong, {res['refuse']} refused "
              f"({time.time() - t0:.0f}s)", flush=True)
    summary["calls"] = dict(calls)
    tot = [sum(summary[s][i] for s in splits.split(",") if s != "regress") for i in range(3)]
    summary["cross_total"] = tot
    print(f"{tag} cross-module total (no regress): {tot[0]} pass, {tot[1]} wrong, {tot[2]} refused", flush=True)
    with open(out / "summary.jsonl", "a") as f:
        f.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
