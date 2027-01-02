"""Fit the multiple-choice option scorer (logistic, pointwise) on bench runs over dev splits only."""
import json, sys, os, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from sklearn.linear_model import LogisticRegression
from nnqa import rank

files = sys.argv[1:]
rows = []
for fn in files:
    for l in open(fn):
        r = json.loads(l)
        if r.get("feats"):
            rows.append(r)
keys = sorted(rows[0]["feats"][0][1].keys())
X, y = [], []
for r in rows:
    for lab, f in r["feats"]:
        X.append([f[k] for k in keys])
        y.append(int(lab == r["gold"]))
m = LogisticRegression(C=1.0, max_iter=3000).fit(np.array(X), np.array(y))
w = {k: float(v) for k, v in zip(keys, m.coef_[0])}
b = float(m.intercept_[0])
# training accuracy and calibration of the softmax confidence
acc = []
confs = []
for r in rows:
    zs = [(lab, b + sum(w[k] * f[k] for k in keys)) for lab, f in r["feats"]]
    mx = max(z for _, z in zs)
    tot = sum(math.exp(z - mx) for _, z in zs)
    lab, z = max(zs, key=lambda x: x[1])
    acc.append(lab == r["gold"])
    confs.append((math.exp(z - mx) / tot, lab == r["gold"]))
print(f"{len(rows)} questions, train accuracy {sum(acc) / len(acc):.3f}")
for th in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
    a = [c for c in confs if c[0] >= th]
    print(f"  conf>={th}: answered {len(a)} precision {sum(x[1] for x in a) / max(1, len(a)):.3f}")
model = json.load(open(rank.MODEL)) if os.path.exists(rank.MODEL) else {}
model["choice"] = {"bias": b, "w": w}
th = 0.9
for t in [x / 100 for x in range(40, 96)]:
    a = [c for c in confs if c[0] >= t]
    if len(a) >= 20 and sum(x[1] for x in a) / len(a) >= 0.85:
        th = t
        break
model.setdefault("thresholds", {})["choice"] = th
json.dump(model, open(rank.MODEL, "w"), indent=1)
print("choice threshold", th, {k: round(v, 2) for k, v in w.items()})
