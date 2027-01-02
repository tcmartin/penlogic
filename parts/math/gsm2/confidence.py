"""A small logistic model that predicts whether the solver's answer is right.

Inputs come from tune rows (dev-train items not used for training): margins of the
models, whether they agree, number of quantities, plan shape. 5-fold cross-validation
on those rows estimates precision at each probability cut; the cut is chosen for a
target precision. Pure Python (no numpy).
usage: confidence.py ROWS.jsonl TARGET OUT.json
"""
import json
import math
import random
import sys
from fractions import Fraction


def feats(r):
    m = r["models"]
    top = m[0]
    f = {"bias": 1.0}
    if top["pred"] is None:
        return None
    mg = top["margin"] if top["margin"] is not None else 0.0
    f["lm"] = math.log1p(min(mg, 1e4)) / 5
    f["inf"] = 1.0 if mg >= 1e8 else 0.0
    preds = {x["pred"] for x in m}
    f["agree"] = 1.0 if len(preds) == 1 else 0.0
    f["minlm"] = math.log1p(min(min((x["margin"] or 0) for x in m), 1e4)) / 5 if f["agree"] else 0.0
    f["nq%d" % min(r["nq"], 7)] = 1.0
    f["tgt"] = 1.0 if r["tgt"] else 0.0
    f["lnv"] = math.log1p(top["nvals"]) / 3
    e = top["expr"] or ""
    f["nder"] = e.count("[") / 3
    f["nconst"] = e.count("C") / 2
    f["nops"] = sum(e.count(o) for o in (" + ", " - ", " * ", " / ")) / 4
    f["onlymul"] = 1.0 if (" + " not in e and " - " not in e and "[+]" not in e and "[-]" not in e) else 0.0
    f["nvote"] = sum(1 for x in m if x["pred"] == top["pred"]) / len(m)
    if "vfail" in r:
        f["vfail"] = 1.0 if r["vfail"] else 0.0
        f["vpass_applied"] = 1.0 if (not r["vfail"] and r["vapplied"]) else 0.0
    f["frame"] = 1.0 if r.get("frame") is not None else 0.0
    f["frame_agree"] = 1.0 if r.get("frame") is not None and r["frame"] == top["pred"] else 0.0
    return f


def train(X, y, l2=0.01, epochs=300, lr=0.5):
    w = {}
    keys = sorted({k for x in X for k in x})
    for k in keys:
        w[k] = 0.0
    n = len(X)
    for _ in range(epochs):
        g = {k: l2 * w[k] for k in keys}
        for x, t in zip(X, y):
            z = sum(w[k] * v for k, v in x.items())
            p = 1 / (1 + math.exp(-max(-30, min(30, z))))
            for k, v in x.items():
                g[k] += (p - t) * v / n
        for k in keys:
            w[k] -= lr * g[k]
    return w


def prob(w, x):
    z = sum(w.get(k, 0.0) * v for k, v in x.items())
    return 1 / (1 + math.exp(-max(-30, min(30, z))))


if __name__ == "__main__":
    rows = [json.loads(l) for l in open(sys.argv[1])]
    target = float(sys.argv[2])
    data = []
    for r in rows:
        f = feats(r)
        if f is None:
            continue
        y = 1 if Fraction(r["models"][0]["pred"]) == Fraction(r["gold"]) else 0
        data.append((f, y))
    random.Random(0).shuffle(data)
    k = 5
    scored = []
    for i in range(k):
        tr = [d for j, d in enumerate(data) if j % k != i]
        te = [d for j, d in enumerate(data) if j % k == i]
        w = train([d[0] for d in tr], [d[1] for d in tr])
        scored += [(prob(w, d[0]), d[1]) for d in te]
    scored.sort(key=lambda t: -t[0])
    n = len(rows)
    best = None
    c = 0
    print("cross-validated precision by cut (n=%d tune items)" % n)
    for i, (p, y) in enumerate(scored):
        c += y
        a = i + 1
        if a % 10 == 0:
            print("  p>=%.3f answered %4d correct %4d precision %.2f" % (p, a, c, c / a))
        if c / a >= target and a >= 10:
            best = (p, a, c)
    w = train([d[0] for d in data], [d[1] for d in data])
    out = {"w": w, "cut": best[0] if best else 2.0, "cv_answered": best[1] if best else 0,
           "cv_correct": best[2] if best else 0, "target": target}
    json.dump(out, open(sys.argv[3], "w"), indent=1)
    print("chosen cut", out["cut"], "cv answered", out["cv_answered"], "correct", out["cv_correct"])
    print("weights", {k: round(v, 2) for k, v in w.items()})
