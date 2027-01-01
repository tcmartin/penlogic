"""Train the per-frame confidence model (nnstruct/confidence.py) on the used blind role sets 1 and 2
(label: the main frame's roles exactly right, no extra role, numbers right) and check its calibration
on blind set 3's dev half. Prints counts only."""
import sys, os, json, collections, math
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "eval"))
import numpy as np
from nnstruct import confidence
from nnstruct.pipeline import parse, _models
from nnstruct.roles import Tree, frames_from_trees, main_frame
from match import match, norm

CORE = ("agent", "theme", "recipient", "beneficiary", "source", "goal", "instrument", "location", "time", "amount")
B = "/home/trevor/Projects/Research/nonneural-structure-blind%s/roleset.jsonl"
amb = _models()["tagger"].amb


def collect(paths, split=None):
    X, y = [], []
    for path in paths:
        for g in (json.loads(l) for l in open(path)):
            if split and g["split"] != split:
                continue
            for text, gold in [(s, g["gold"]) for s in g["sentences"]] + [(d["text"], d["gold"]) for d in g["distractors"]]:
                try:
                    trees = [Tree(x) for x in parse(text, repair=True) if x]
                    fr = main_frame(frames_from_trees(trees), trees)
                except Exception:
                    continue
                if fr is None:
                    continue
                T = [t for t in trees if t.w[0].sent == fr["sent"]][0]
                roles = {r: f for r, f in fr["roles"].items() if r in CORE}
                ok = all(match(v, roles.get(r)) for r, v in gold["roles"].items()) and not [r for r in roles if r not in gold["roles"]]
                nums = {k.lower(): float(v) for k, v in fr["numbers"].items()}
                ok = ok and all(nums.get(k.lower()) == float(v) for k, v in gold.get("numbers", {}).items())
                ok = ok and bool(fr["neg"]) == bool(gold.get("negated", False))
                X.append(confidence.features(fr, T, amb)); y.append(int(ok))
    return X, y


Xtr, ytr = collect([B % "", B % "2"])
Xdv, ydv = collect([B % "3"], split="dev")
print("train frames %d (exactly right %d); blind-3 dev frames %d (exactly right %d)" % (len(ytr), sum(ytr), len(ydv), sum(ydv)), flush=True)
keys = sorted({k for x in Xtr for k in x})
idx = {k: i for i, k in enumerate(keys)}


def mat(X):
    A = np.zeros((len(X), len(keys)))
    for r, x in enumerate(X):
        for k, v in x.items():
            if k in idx:
                A[r, idx[k]] = v
    return A


A, a = mat(Xtr), np.array(ytr, float)
w = np.zeros(len(keys))
lam = 1.0
for it in range(3000):
    p = 1 / (1 + np.exp(-(A @ w)))
    g = A.T @ (p - a) / len(a) + lam * w / len(a)
    w -= 0.5 * g
D, d = mat(Xdv), np.array(ydv, float)
zd = D @ w
print("before Platt scaling: mean confidence %.3f vs accuracy %.3f" % ((1 / (1 + np.exp(-zd))).mean(), d.mean()))
# Platt scaling on the dev half: p = sigmoid(a z + b)
a_, b_ = 1.0, 0.0
for it in range(5000):
    p = 1 / (1 + np.exp(-(a_ * zd + b_)))
    a_ -= 0.5 * ((p - d) * zd).mean(); b_ -= 0.5 * (p - d).mean()
pd = 1 / (1 + np.exp(-(a_ * zd + b_)))
print("Platt scaling on blind-3 dev: a %.3f b %.3f" % (a_, b_))


def auc(p, y):
    o = np.argsort(p)
    r = np.empty(len(p)); r[o] = np.arange(1, len(p) + 1)
    npos = y.sum(); nneg = len(y) - npos
    return (r[y == 1].sum() - npos * (npos + 1) / 2) / max(1, npos * nneg)


print("blind-3 dev: AUC %.3f; mean confidence %.3f vs accuracy %.3f" % (auc(pd, d), pd.mean(), d.mean()))
print("reliability (confidence bin: frames, mean confidence, share exactly right):")
for lo, hi in ((0, .3), (.3, .5), (.5, .7), (.7, .85), (.85, 1.01)):
    m = (pd >= lo) & (pd < hi)
    if m.sum():
        print("   %.2f-%.2f: %4d  %.2f  %.2f" % (lo, min(hi, 1), m.sum(), pd[m].mean(), d[m].mean()))
for t in (0.5, 0.6, 0.7, 0.8):
    m = pd >= t
    print("   keep frames with confidence >= %.1f: %d of %d kept, %.1f%% of kept exactly right" % (t, m.sum(), len(d), 100 * d[m].mean() if m.sum() else 0))
W = {k: float(w[i]) * a_ for k, i in idx.items() if abs(w[i]) > 1e-6}
W["bias"] = W.get("bias", 0.0) + b_
json.dump(W, open(os.path.join(confidence.SHARED, "confidence.json"), "w"))
print("saved")
