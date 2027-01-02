"""Confidence model with problem words, trained on dev-train outcomes.

Training rows: the per-item log of the last training round (online top-plan correctness on
dev-train[0:5000]). Check rows: tune rows from tune.py (dev-train[5000:], never trained on).
Features: words of the problem (presence), number of quantities, margin, number of distinct
candidate values, model agreement. Logistic regression by SGD, pure Python.
usage: confidence2.py OUT.json TARGET TUNE_ROWS.jsonl ITEMLOG1.jsonl [ITEMLOG2 ...]
"""
import json
import math
import random
import re
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fractions import Fraction
from data import load
from quant import stem


def text_feats(question):
    words = set(stem(w) for w in re.findall(r"[a-z]+|\$|%", question.lower()))
    f = {"w:" + w: 1.0 for w in words if len(w) > 2 or w in ("$", "%")}
    return f


def row_feats(question, nq, margin, nvals, agree=None):
    f = text_feats(question)
    f["bias"] = 1.0
    f["nq%d" % min(nq, 8)] = 1.0
    m = 0.0 if margin is None else min(margin, 1e4)
    f["lm"] = math.log1p(m) / 5
    f["inf"] = 1.0 if margin is not None and margin >= 1e8 else 0.0
    f["lnv"] = math.log1p(nvals) / 3
    if agree is not None:
        f["agree"] = 1.0 if agree else 0.0
    return f


def sgd(data, epochs=8, lr=0.05, l2=1e-4, seed=0):
    w = {}
    rnd = random.Random(seed)
    data = list(data)
    for ep in range(epochs):
        rnd.shuffle(data)
        for f, y in data:
            z = sum(w.get(k, 0.0) * v for k, v in f.items())
            p = 1 / (1 + math.exp(-max(-30, min(30, z))))
            g = p - y
            for k, v in f.items():
                w[k] = w.get(k, 0.0) * (1 - lr * l2) - lr * g * v
    return w


def prob(w, f):
    z = sum(w.get(k, 0.0) * v for k, v in f.items())
    return 1 / (1 + math.exp(-max(-30, min(30, z))))


if __name__ == "__main__":
    out, target, tune_rows = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    logs = sys.argv[4:]
    q = {x["id"]: x for x in load("train")}
    train = []
    for lf in logs:
        for l in open(lf):
            r = json.loads(l)
            train.append((row_feats(q[r["id"]]["question"], r["nq"], r["margin"], r["nvals"]), 1 if r["top_ok"] else 0))
    w = sgd(train)
    rows = [json.loads(l) for l in open(tune_rows)]
    scored = []
    for r in rows:
        m = r["models"][0]
        if m["pred"] is None:
            continue
        f = row_feats(q[r["id"]]["question"], r["nq"], m["margin"], m["nvals"])
        y = Fraction(m["pred"]) == Fraction(r["gold"])
        scored.append((prob(w, f), y, r["id"]))
    scored.sort(key=lambda t: -t[0])
    c = 0
    best = None
    print("tune items %d, answered by top plan %d" % (len(rows), len(scored)))
    for i, (p, y, _) in enumerate(scored):
        c += y
        a = i + 1
        if a in (5, 10, 15, 20, 30, 40, 50, 75, 100, 150, 200):
            print("  p>=%.3f answered %4d correct %4d precision %.2f" % (p, a, c, c / a))
        if c / a >= target and a >= 10:
            best = (p, a, c)
    json.dump({"w": w, "cut": best[0] if best else 2.0, "tune_answered": best[1] if best else 0,
               "tune_correct": best[2] if best else 0, "target": target}, open(out, "w"))
    print("cut", best)
