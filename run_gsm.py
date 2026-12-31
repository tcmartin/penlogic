"""Score the GSM8K solver on a split.

python run_gsm.py dev       -> prints the precision/coverage curve and picks the
                               score-margin threshold (lowest one with dev precision >= 0.3),
                               saving it into gsm_weights.json
python run_gsm.py heldout   -> uses the saved threshold
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from data_split import load
from grade import gsm_correct
from gsm_solver import load_model, solve

TARGET_PRECISION = 0.3

if __name__ == "__main__":
    split = sys.argv[1]
    path = os.path.join(HERE, "gsm_weights.json")
    model, thr = load_model(path)
    rows = []
    for x in load("gsm8k", split):
        ans, conf, expr = solve(x["question"], model)
        ok = ans is not None and gsm_correct(ans, x["answer"])
        rows.append({"id": x["id"], "pred": ans, "conf": conf, "expr": expr, "gold": x["answer"], "correct": ok})
    n = len(rows)
    if split == "dev":
        print("threshold  answered  correct  precision  accuracy")
        best = None
        margins = sorted(r["conf"] for r in rows if r["pred"] is not None)
        for t in [margins[int(len(margins) * q / 20)] for q in range(20)]:
            a = [r for r in rows if r["pred"] is not None and r["conf"] >= t]
            c = sum(r["correct"] for r in a)
            p = c / len(a) if a else 0
            print("%9.3g %9d %8d %9.2f %9.3f" % (t, len(a), c, p, c / n))
            if best is None and a and p >= TARGET_PRECISION:
                best = t
        thr = best if best is not None else float("inf")
        d = json.load(open(path))
        d["threshold"] = thr
        json.dump(d, open(path, "w"))
        print("chosen threshold", thr)
    for r in rows:
        if r["pred"] is not None and r["conf"] < thr:
            r["pred"] = None
            r["correct"] = False
    a = sum(r["pred"] is not None for r in rows)
    c = sum(r["correct"] for r in rows)
    print("GSM8K %s: n=%d answered=%d correct=%d accuracy=%.1f%% precision=%s" % (
        split, n, a, c, 100 * c / n, ("%.1f%%" % (100 * c / a)) if a else "-"))
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "gsm8k_%s.jsonl" % split), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
