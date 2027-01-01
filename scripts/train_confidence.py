"""Train the per-frame confidence model (nnstruct/confidence.py) on the used blind role sets 1 and 2
(label: the main frame's roles exactly right, no extra role, numbers right) and check its calibration
on blind set 3's dev half. Prints counts only."""
import sys, os, json, collections, math
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "eval"))
import numpy as np
import functools
print = functools.partial(print, flush=True)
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
                ok = all(match(v, roles.get(r)) for r, v in gold["roles"].items())
                if os.environ.get("CONF_LABEL", "exact") == "exact":
                    ok = ok and not [r for r in roles if r not in gold["roles"]]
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


def fit(A, a, lam=3.0, iters=3000):
    w = np.zeros(A.shape[1])
    for it in range(iters):
        p = 1 / (1 + np.exp(-(A @ w)))
        w -= 0.5 * (A.T @ (p - a) / len(a) + lam * w / len(a))
    return w


def auc(p, y):
    o = np.argsort(p)
    r = np.empty(len(p)); r[o] = np.arange(1, len(p) + 1)
    npos = y.sum(); nneg = len(y) - npos
    return (r[y == 1].sum() - npos * (npos + 1) / 2) / max(1, npos * nneg)


A, a = mat(Xtr), np.array(ytr, float)
D, d = mat(Xdv), np.array(ydv, float)
w = fit(A, a)
print("trained on sets 1+2, tested on blind-3 dev: AUC %.3f" % auc(D @ w, d))
# 5-fold cross-validation on blind-3 dev, training on sets 1+2 plus the other dev folds
fold = np.arange(len(d)) % 5
zcv = np.zeros(len(d))
for k in range(5):
    tr = fold != k
    wk = fit(np.vstack([A, D[tr]]), np.concatenate([a, d[tr]]))
    zcv[~tr] = D[~tr] @ wk
print("cross-validated on blind-3 dev (folds held out): AUC %.3f" % auc(zcv, d))
# Platt scaling fitted on the cross-validated scores
a_, b_ = 1.0, 0.0
for it in range(5000):
    p = 1 / (1 + np.exp(-(a_ * zcv + b_)))
    a_ -= 0.5 * ((p - d) * zcv).mean(); b_ -= 0.5 * (p - d).mean()
pd = 1 / (1 + np.exp(-(a_ * zcv + b_)))
print("Platt a %.3f b %.3f; cross-validated reliability:" % (a_, b_))
for lo, hi in ((0, .3), (.3, .5), (.5, .7), (.7, .85), (.85, 1.01)):
    m = (pd >= lo) & (pd < hi)
    if m.sum():
        print("   %.2f-%.2f: %4d  mean conf %.2f  exactly right %.2f" % (lo, min(hi, 1), m.sum(), pd[m].mean(), d[m].mean()))
for t in (0.5, 0.6, 0.7, 0.8):
    m = pd >= t
    print("   keep confidence >= %.1f: %d of %d kept, %.1f%% of kept exactly right" % (t, m.sum(), len(d), 100 * d[m].mean() if m.sum() else 0))
w = fit(np.vstack([A, D]), np.concatenate([a, d]))
W = {k: float(w[i]) * a_ for k, i in idx.items() if abs(w[i]) > 1e-6}
W["bias"] = W.get("bias", 0.0) + b_
json.dump(W, open(os.path.join(confidence.SHARED, "confidence.json"), "w"))
print("saved")
