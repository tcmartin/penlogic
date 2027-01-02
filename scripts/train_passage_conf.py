"""Fit the per-passage confidence (nnstruct/passage.py: passage_features -> passage_confidence).

Input: feature dumps written by eval/passages.py (DUMP=...) and dev/run_visible.py (DUMP=...): one line
per passage that produced a candidate answer, with the features and whether that answer was right.
Label: the candidate answer is right. Model: L2 logistic regression. Reported: 5-fold cross-validated
reliability by bins and the +1 / -2 / 0 utility of answering only when confidence > 2/3, per source.
usage: train_passage_conf.py dump1.jsonl [dump2.jsonl ...]     Prints counts only."""
import sys, os, json, math, random
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from nnstruct.config import SHARED

rows = []
for path in sys.argv[1:]:
    src = os.path.basename(path).replace(".jsonl", "")
    for l in open(path):
        d = json.loads(l)
        d["src"] = src
        rows.append(d)
keys = sorted({k for r in rows for k in r["f"]})


def fit(data, lam=1.0, iters=4000, lr=0.5):
    w = {k: 0.0 for k in keys}
    n = len(data)
    for it in range(iters):
        g = {k: 0.0 for k in keys}
        for r in data:
            z = sum(w[k] * v for k, v in r["f"].items())
            p = 1 / (1 + math.exp(-max(-30, min(30, z))))
            for k, v in r["f"].items():
                g[k] += (p - r["right"]) * v
        for k in keys:
            w[k] -= lr * (g[k] / n + (lam * w[k] / n if k != "bias" else 0.0))
    return w


def prob(w, r):
    z = sum(w.get(k, 0.0) * v for k, v in r["f"].items())
    return 1 / (1 + math.exp(-max(-30, min(30, z))))


random.seed(0)
order = list(range(len(rows)))
random.shuffle(order)
fold = {i: k % 5 for k, i in enumerate(order)}
cv = [None] * len(rows)
for k in range(5):
    w = fit([r for i, r in enumerate(rows) if fold[i] != k], iters=1500)
    for i, r in enumerate(rows):
        if fold[i] == k:
            cv[i] = prob(w, r)
print("passages with a candidate answer: %d (right %d)" % (len(rows), sum(r["right"] for r in rows)))
print("5-fold cross-validated reliability:")
ece = 0.0
for b in range(10):
    sel = [(p, r["right"]) for p, r in zip(cv, rows) if b / 10 <= p < (b + 1) / 10 + (1e-9 if b == 9 else 0)]
    if sel:
        mp = sum(p for p, _ in sel) / len(sel); my = sum(y for _, y in sel) / len(sel)
        ece += abs(mp - my) * len(sel)
        print("   %.1f-%.1f: %4d  mean confidence %.2f  right %.2f" % (b / 10, b / 10 + .1, len(sel), mp, my))
print("   expected calibration error %.3f" % (ece / max(1, len(rows))))
for src in sorted({r["src"] for r in rows}) + ["all"]:
    idx = [i for i, r in enumerate(rows) if src == "all" or r["src"] == src]
    right_all = sum(rows[i]["right"] for i in idx)
    ans = [i for i in idx if cv[i] > 2 / 3]
    r_ = sum(rows[i]["right"] for i in ans); w_ = len(ans) - r_
    print("%-14s candidates %3d (right %3d, score if all answered %4d) | answered at >2/3: %3d, right %3d, wrong %3d, score %4d" % (
        src, len(idx), right_all, right_all - 2 * (len(idx) - right_all), len(ans), r_, w_, r_ - 2 * w_))
w = fit(rows)
json.dump({k: round(v, 5) for k, v in w.items()}, open(os.path.join(SHARED, "passage_conf.json"), "w"), indent=0)
print("weights:", {k: round(v, 2) for k, v in sorted(w.items(), key=lambda x: -abs(x[1]))[:12]})
print("saved models/passage_conf.json")
