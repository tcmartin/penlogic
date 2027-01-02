"""math-freeze-6 decision: the step ranker plus freeze-4 and frameform2 as extra readers.

For each problem the candidate answer is the ranker's top answer. A logistic model, fitted on the
tune slice (dev-train 5000-5983, never trained on), turns search features into P(right):
  log p1, p1 - p2, all number swaps give the same program, integral answer, unused problem
  numbers, steps, and agreement with freeze-4 and frameform2 (agree / disagree / silent).
A reader that disagrees with the ranker means refuse. When the ranker is not confident, a reader's
own answer can still be given if that reader's tune precision is high enough.
Answer only where expected utility is positive: P(right) * 1 - (1 - P(right)) * 2 > 0, i.e. P > 2/3.

usage: decide6.py TUNE_STEP.json TUNE_READERS.json[,more] SET_STEP.json SET_READERS.json[,more] [--margin M]
Prints counts only.
"""
import sys, json, math
from fractions import Fraction
import numpy as np


def load_many(spec):
    out = {}
    for p in spec.split(","):
        out.update(json.load(open(p)))
    return out


def same(a, b):
    try:
        return Fraction(a) == Fraction(b)
    except (TypeError, ValueError, ZeroDivisionError):
        return False


PASS = {}


def pass_answer(k):
    p = PASS.get(k) or {}
    return (p.get("q") or {}).get("answer")


def feats(s, r, k=None):
    f4 = r.get("f4") if r else None
    ff2 = r.get("ff2") if r else None
    pa = pass_answer(k)
    p1, p2 = s.get("p1", 0.0), s.get("p2", 0.0)
    pred = s.get("pred")
    sw = 1.0 if s.get("swap_tried", 0) > 0 and s.get("swap_ok") == s.get("swap_tried") else 0.0
    return [1.0, math.log(max(p1, 1e-6)), p1 - p2, sw, float(bool(s.get("int"))), min(3, s.get("unused", 0)) / 3.0,
            min(6, s.get("steps", 0)) / 6.0,
            1.0 if f4 is not None and same(f4, pred) else 0.0, 1.0 if f4 is not None and not same(f4, pred) else 0.0,
            1.0 if ff2 is not None and same(ff2, pred) else 0.0, 1.0 if ff2 is not None and not same(ff2, pred) else 0.0,
            1.0 if pa is not None and same(pa, pred) else 0.0, 1.0 if pa is not None and not same(pa, pred) else 0.0]


def fit(X, y, l2=1.0, iters=500):
    X, y = np.array(X), np.array(y, dtype=float)
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (p - y) + l2 * np.r_[0, w[1:]]
        H = X.T @ (X * (p * (1 - p))[:, None]) + l2 * np.diag(np.r_[1e-6, np.ones(len(w) - 1)])
        w -= np.linalg.solve(H, g)
    return w


PASS_VETO = "--pass-veto" in sys.argv


def decide(s, r, w, reader_ok, k=None):
    """Return (answer, how, prob) or (None, reason, prob).
    1. The ranker's top answer when its calibrated P(right) > 2/3 and no reader disagrees.
    2. Otherwise a reader's answer (freeze-4, frameform2) only when it equals the ranker's top
       answer: on tune freeze-4 is right 13 of 15 times when it agrees and 26 of 40 when it doesn't."""
    pred = s.get("pred") if s else None
    f4 = r.get("f4") if r else None
    ff2 = r.get("ff2") if r else None
    pa = pass_answer(k)
    if pred is None:
        return None, "no-ranker", 0.0
    p = 1 / (1 + math.exp(-float(np.dot(w, feats(s, r, k)))))
    disagree = (f4 is not None and not same(f4, pred)) or (ff2 is not None and not same(ff2, pred))
    if PASS_VETO and pa is not None and not same(pa, pred):
        disagree = True
    if disagree:
        return None, "disagree", p
    if p > 2 / 3:
        return pred, "ranker", p
    if f4 is not None and same(f4, pred):
        return pred, "f4+ranker", p
    if ff2 is not None and same(ff2, pred):
        return pred, "ff2+ranker", p
    return None, "refuse", p


def main():
    import glob
    sys.path.insert(0, "gsm2")
    import stepper as SP
    setname = next((x.split("=", 1)[1] for x in sys.argv if x.startswith("--set=")), None)
    PASS.update(SP.load_passages(None))          # tune side (dev-train originals)
    SETPASS = SP.load_passages(setname)
    ts, tr, ss, sr = (load_many(a) for a in [x for x in sys.argv[1:] if not x.startswith('--')][:4])
    X, y = [], []
    for k, s in ts.items():
        if s.get("pred") is None:
            continue
        X.append(feats(s, tr.get(k), k))
        y.append(1 if same(s["pred"], s["gold"]) else 0)
    w = fit(X, y)
    # reader precision on tune when the ranker is not used
    reader_ok = {}
    for name in ("f4", "ff2"):
        vals = [same(r[name], r["gold"]) for r in tr.values() if r.get(name) is not None]
        reader_ok[name] = (sum(vals) + 1) / (len(vals) + 2) if vals else 0.0
    print("calibrator fitted on %d tune problems; reader tune precision %s" % (len(y), {k: round(v, 3) for k, v in reader_ok.items()}))
    for name, S, R in (("tune", ts, tr), ("set", ss, sr)):
        if name == "set":
            PASS.clear(); PASS.update(SETPASS)
        a = r_ = 0
        hows = {}
        ids = set(S) | set(R)
        for k in ids:
            s, r = S.get(k, {}), R.get(k)
            gold = (s or {}).get("gold") or (r or {}).get("gold")
            ans, how, p = decide(s, r, w, reader_ok, k)
            if ans is None:
                continue
            ok = same(ans, gold)
            a += 1; r_ += ok
            h = hows.setdefault(how, [0, 0]); h[0] += 1; h[1] += ok
        n = len(ids)
        print("%s: n %d answered %d right %d wrong %d refused %d score(+1/-2) %d  by reader %s" % (
            name, n, a, r_, a - r_, n - a, r_ - 2 * (a - r_), hows))
    json.dump({"w": list(map(float, w)), "reader_ok": reader_ok}, open("gsm2/results/decide6_calib.json", "w"))


if __name__ == "__main__":
    main()
