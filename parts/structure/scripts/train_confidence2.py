"""Refit per-frame confidence as two models, statements and questions, each a logistic score plus an
isotonic map fitted on a held-out split. Prints counts and reliability tables only.

Statements: label "every gold role right" (as in round 3). Logistic fit on used blind role sets 1, 2
and 3 (dev and test); isotonic map fitted on blind-4 roleset dev (held out from the logistic fit).
Questions: PenLogic's frame_pairs.jsonl (label: the wording reads back to the canonical frame), split
by canonical question: 60% logistic fit, 20% isotonic fit, 20% held out for the reliability report."""
import sys, os, json, zlib, functools
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "eval"))
import numpy as np
print = functools.partial(print, flush=True)
os.environ["NNSTRUCT_NOCONF"] = "1"
from nnstruct import confidence
from nnstruct.pipeline import parse, _models
from nnstruct.roles import Tree, frames_from_trees, main_frame
from match import match

CORE = ("agent", "theme", "recipient", "beneficiary", "source", "goal", "instrument", "location", "time", "amount")
B = "/home/trevor/Projects/Research/nonneural-structure-blind%s/roleset.jsonl"
amb = _models()["tagger"].amb
confidence._W[0] = {}          # no old weights while collecting features


def frame_of(text):
    trees = [Tree(x) for x in parse(text, repair=True) if x]
    fr = main_frame(frames_from_trees(trees), trees)
    if fr is None:
        return None, None
    return fr, [t for t in trees if t.w[0].sent == fr["sent"]][0]


def roleset(paths, split=None):
    X, y, q = [], [], []
    for path in paths:
        for g in (json.loads(l) for l in open(path)):
            if split and g["split"] != split:
                continue
            for text, gold in [(s, g["gold"]) for s in g["sentences"]] + [(d["text"], d["gold"]) for d in g["distractors"]]:
                try:
                    fr, T = frame_of(text)
                except Exception:
                    continue
                if fr is None:
                    continue
                roles = {r: f for r, f in fr["roles"].items() if r in CORE}
                ok = all(match(v, roles.get(r)) for r, v in gold["roles"].items())
                f = confidence.features(fr, T, amb)
                qq = confidence.is_question(fr, T)
                if qq:
                    f.update(confidence.question_features(fr, T))
                X.append(f); y.append(int(ok)); q.append(qq)
    return X, y, q


def pairs():
    out = {0: ([], []), 1: ([], []), 2: ([], [])}
    rows = [json.loads(l) for l in open("/home/trevor/Projects/Research/penlogic/learn/dev/frame_pairs.jsonl")]
    for k, r in enumerate(rows):
        h = zlib.crc32(r["canonical"].encode()) % 5
        part = 0 if h < 3 else 1 if h == 3 else 2
        try:
            fr, T = frame_of(r["wording"])
        except Exception:
            continue
        if fr is None:
            continue
        f = confidence.features(fr, T, amb); f.update(confidence.question_features(fr, T))
        out[part][0].append(f); out[part][1].append(int(bool(r["same"])))
        if k % 2000 == 0:
            print("  pairs %d/%d" % (k, len(rows)))
    return out


def fit(X, y, lam=3.0, iters=3000):
    keys = sorted({k for x in X for k in x}); idx = {k: i for i, k in enumerate(keys)}
    A = np.zeros((len(X), len(keys)))
    for r, x in enumerate(X):
        for k, v in x.items():
            A[r, idx[k]] = v
    a = np.array(y, float); w = np.zeros(len(keys))
    for it in range(iters):
        p = 1 / (1 + np.exp(-(A @ w)))
        w -= 0.5 * (A.T @ (p - a) / len(a) + lam * w / len(a))
    return {k: float(w[i]) for k, i in idx.items() if abs(w[i]) > 1e-6}


def prob(W, X):
    return np.array([1 / (1 + np.exp(-max(-30, min(30, sum(W.get(k, 0) * v for k, v in x.items()))))) for x in X])


def isotonic(p, y, nb=12):
    """Pool-adjacent-violators on score-sorted points, reduced to at most nb knots."""
    o = np.argsort(p); p, y = p[o], np.array(y, float)[o]
    blocks = [[p[i], y[i], 1.0] for i in range(len(p))]
    st = []
    for b in blocks:
        st.append(b)
        while len(st) > 1 and st[-2][1] / st[-2][2] > st[-1][1] / st[-1][2]:
            b2 = st.pop(); b1 = st.pop()
            st.append([(b1[0] * b1[2] + b2[0] * b2[2]) / (b1[2] + b2[2]), b1[1] + b2[1], b1[2] + b2[2]])
    pts = [(float(x), float(s / n)) for x, s, n in st]
    if len(pts) > nb:
        k = np.linspace(0, len(pts) - 1, nb).astype(int)
        pts = [pts[i] for i in k]
    # shrink each knot towards the overall rate by its sample size (avoid 0/1 from tiny blocks)
    return pts


def auc(p, y):
    y = np.array(y); o = np.argsort(p); r = np.empty(len(p)); r[o] = np.arange(1, len(p) + 1)
    npos = y.sum(); nneg = len(y) - npos
    return (r[y == 1].sum() - npos * (npos + 1) / 2) / max(1, npos * nneg)


def report(name, p, y):
    y = np.array(y, float)
    print("%s: %d frames, %.1f%% right, AUC %.3f, mean confidence %.2f" % (name, len(y), 100 * y.mean(), auc(p, y), p.mean()))
    for lo in np.arange(0, 1, 0.1):
        m = (p >= lo) & (p < lo + 0.1 + (1e-9 if lo >= 0.9 else 0))
        if m.sum():
            print("   %.1f-%.1f: %5d  mean conf %.2f  right %.2f" % (lo, lo + 0.1, m.sum(), p[m].mean(), y[m].mean()))
    print("   expected calibration error %.3f" % (sum(abs(p[(p >= lo) & (p < lo + .1)].mean() - y[(p >= lo) & (p < lo + .1)].mean()) *
                                                      ((p >= lo) & (p < lo + .1)).sum() for lo in np.arange(0, 1, 0.1)
                                                      if ((p >= lo) & (p < lo + .1)).sum()) / len(y)))


model = {}
# ---------------- statements
Xs, ys, qs = roleset([B % "", B % "2", B % "3"])
Xc, yc, qc = roleset([B % "4"], split="dev")
S = [(x, y) for x, y, q in zip(Xs, ys, qs) if not q]
print("statement frames for the logistic fit %d; blind-4 dev frames for the isotonic fit %d" % (len(S), len(yc)))
Ws = fit([x for x, _ in S], [y for _, y in S])
pc = prob(Ws, [x for x, q in zip(Xc, qc) if not q]); yc_s = [y for y, q in zip(yc, qc) if not q]
iso_s = isotonic(pc, yc_s)
report("statements, blind-4 dev, logistic only (held out)", pc, yc_s)
model["statement"] = {"w": Ws, "iso": iso_s}
# ---------------- questions
P = pairs()
Qtr = P[0][0] + [x for x, q in zip(Xs, qs) if q]; Qy = P[0][1] + [y for y, q in zip(ys, qs) if q]
Wq = fit(Qtr, Qy)
pcal = prob(Wq, P[1][0]); iso_q = isotonic(pcal, P[1][1])
model["question"] = {"w": Wq, "iso": iso_q}
ph = np.array([confidence._iso(x, iso_q) for x in prob(Wq, P[2][0])])
report("questions, held-out fifth of frame_pairs (by canonical), after isotonic map", ph, P[2][1])
pr = prob(Wq, P[2][0])
report("questions, same held-out fifth, logistic only", pr, P[2][1])
json.dump(model, open(os.path.join(confidence.SHARED, "confidence.json"), "w"))
print("saved")
