"""When to refuse: a calibrated probability that the chosen answer is right.

With a wrong answer scored -2 and a refusal 0, answering pays only when
P(right) > 2/3. This fits a logistic model of P(right | the chosen candidate and
its pool) on labelled training pools (MBPP training tasks; the chooser is the frozen
ranker) and refuses below a threshold.

Features: ranker score, margin to the runner-up, whether the runner-up behaves the
same, hard-check flags, source, cluster share, property log-likelihood, crash rate,
coincidence shape (literal subscripts, unexplained numbers), one-element position
sensitivity, number of candidates and of distinct behaviours, yes/no task.

usage: .venv/bin/python abstain.py fit TRAIN_POOLS --eval POOLS [--weights W.json] [--out data/abstain.json]
"""
import argparse
import json
import math
import os

import rank
import rank_fit
import specs

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "abstain.json")


def pool_features(feats, cands, w, task=None):
    """(index of the chosen candidate, feature dict) for one pool."""
    import solve2
    sc = [rank.score(f, w) for f in feats]
    order = sorted(range(len(sc)), key=lambda k: -sc[k])
    i = order[0]
    f = feats[i]
    g = {"bias": 1.0, "score": sc[i], "margin": (sc[i] - sc[order[1]]) if len(order) > 1 else 5.0,
         "single": 1.0 if len(order) == 1 else 0.0, "flagged": 1.0 if solve2.flagged(f) else 0.0,
         "log_ncands": math.log(1 + len(feats))}
    for k in ("clu_share", "clu_log", "spec_llr", "err", "const_idx", "magic", "pos_sens", "type_bad",
              "spec_conf_viol", "lm_bpt", "align_lift", "icl_oracle", "sim", "desc_const_used", "n_edits"):
        if k in f:
            g[k] = float(f[k])
    g["src_" + rank.src_kind(cands[i]["source"]).split("-")[0]] = 1.0
    if len(order) > 1:
        # does the runner-up (a different program) agree with the choice on the generated inputs?
        g["runner_same_cluster"] = 1.0 if feats[order[1]].get("clu_log") == f.get("clu_log") and \
            abs(feats[order[1]].get("clu_share", 0) - f.get("clu_share", 0)) < 1e-9 else 0.0
    return i, g


def dataset(pools, w, sm):
    X, y, keys = [], [], []
    for key, feats, labels, cands in rank_fit.rows_for(pools, sm):
        if not feats:
            continue
        i, g = pool_features(feats, cands, w)
        X.append(g)
        y.append(1.0 if labels[i] else 0.0)
        keys.append(key)
    return X, y, keys


def fit(X, y, l2=1.0, iters=3000):
    import numpy as np
    names = sorted({k for x in X for k in x})
    A = np.array([[x.get(k, 0.0) for k in names] for x in X])
    mu, sd = A.mean(0), A.std(0) + 1e-6
    mu[names.index("bias")], sd[names.index("bias")] = 0.0, 1.0
    Z = (A - mu) / sd
    t = np.array(y)
    b = np.zeros(len(names))
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(Z @ b)))
        g = Z.T @ (p - t) / len(t) + l2 * b / len(t)
        b -= 0.5 * g
    coef = b / sd
    coef[names.index("bias")] = b[names.index("bias")] - float((b / sd) @ mu)
    return dict(zip(names, coef.tolist()))


def prob(model, g):
    z = sum(model.get(k, 0.0) * v for k, v in g.items())
    p = 1 / (1 + math.exp(-max(-30, min(30, z))))
    if "__recal" in model:
        p = recal(p, *model["__recal"])
    return p


def blind_score(ps, ys, thr):
    right = sum(1 for p, y in zip(ps, ys) if p >= thr and y)
    wrong = sum(1 for p, y in zip(ps, ys) if p >= thr and not y)
    return right, wrong, len(ps) - right - wrong, right - 2 * wrong


def cross_validate(X, y, keys, l2=1.0, k=5, seed=0):
    """Out-of-fold probabilities (folds by task)."""
    import random
    idx = list(range(len(y)))
    random.Random(seed).shuffle(idx)
    fold = {i: n % k for n, i in enumerate(idx)}
    oof = [0.0] * len(y)
    for f in range(k):
        tr = [i for i in idx if fold[i] != f]
        m = fit([X[i] for i in tr], [y[i] for i in tr], l2)
        for i in idx:
            if fold[i] == f:
                oof[i] = prob(m, X[i])
    return oof


def calibrate(ps, ys):
    """Platt-style recalibration on out-of-fold probabilities: p' = sigmoid(a * logit(p) + b)."""
    import numpy as np
    z = np.array([math.log(max(1e-6, p) / max(1e-6, 1 - p)) for p in ps])
    t = np.array(ys)
    a, b = 1.0, 0.0
    for _ in range(4000):
        q = 1 / (1 + np.exp(-(a * z + b)))
        ga = float(((q - t) * z).mean())
        gb = float((q - t).mean())
        a -= 0.5 * ga
        b -= 0.5 * gb
    return a, b


def recal(p, a, b):
    z = math.log(max(1e-6, p) / max(1e-6, 1 - p))
    return 1 / (1 + math.exp(-(a * z + b)))


def table(ps, ys, bins=(0.0, 0.3, 0.5, 2 / 3, 0.8, 0.9, 1.01)):
    rows = []
    for lo, hi in zip(bins, bins[1:]):
        sel = [y for p, y in zip(ps, ys) if lo <= p < hi]
        psel = [p for p in ps if lo <= p < hi]
        if sel:
            rows.append(f"[{lo:.2f},{hi:.2f}) n={len(sel):4d} predicted {sum(psel) / len(psel):.2f} actual {sum(sel) / len(sel):.2f}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("pools")
    ap.add_argument("--eval", default="")
    ap.add_argument("--cal", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--weights", default=os.path.join(HERE, "data", "rank_weights4.json"))
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--l2", type=float, default=1.0)
    a = ap.parse_args()
    sm = specs.SpecModel.load()
    w = json.load(open(a.weights))
    X, y, keys = dataset(a.pools, w, sm)
    if a.cmd == "trainsplit":
        # logistic on 2/3 of the training pools, Platt on the other 1/3 (a large split, no dev)
        import hashlib
        part = [int(hashlib.sha1(k.encode()).hexdigest(), 16) % 3 for k in keys]
        XA = [x for x, p_ in zip(X, part) if p_ != 0]
        yA = [t for t, p_ in zip(y, part) if p_ != 0]
        model = fit(XA, yA, a.l2)
        pb = [prob(model, x) for x, p_ in zip(X, part) if p_ == 0]
        yb = [t for t, p_ in zip(y, part) if p_ == 0]
        ca, cb = calibrate(pb, yb)
        print(f"logistic on {len(yA)} training pools, Platt on {len(yb)}: a={ca:.3f} b={cb:.3f}")
        print("calibration split before Platt:")
        for r in table(pb, yb):
            print("   ", r)
        model["__recal"] = [ca, cb]
        model["__threshold"] = 2 / 3
        json.dump(model, open(a.out, "w"), indent=1)
        return
    if a.cmd == "score":
        # score a saved refusal model (--model) on pools: calibration table and the 2/3 threshold
        m = json.load(open(a.model))
        ps = [prob(m, g) for g in X]
        for r in table(ps, y):
            print("   ", r)
        print("threshold 2/3: right/wrong/refused/score", blind_score(ps, y, m.get("__threshold", 2 / 3)))
        return
    if a.cmd == "split":
        # logistic on the training pools; Platt recalibration on a separate split (--cal);
        # measured on --eval. With --cal == --eval, a 2-fold split by task inside that set is used.
        model = fit(X, y, a.l2)
        Xc, yc, kc = dataset(a.cal, w, sm)
        raw = [prob(model, g) for g in Xc]
        if a.cal == a.eval:
            import hashlib
            half = [int(hashlib.sha1(k.encode()).hexdigest(), 16) % 2 for k in kc]
            res = [0, 0, 0, 0]
            for f in (0, 1):
                ca, cb = calibrate([p for p, hf in zip(raw, half) if hf != f], [t for t, hf in zip(yc, half) if hf != f])
                ps = [recal(p, ca, cb) for p, hf in zip(raw, half) if hf == f]
                ys = [t for t, hf in zip(yc, half) if hf == f]
                for i, v in enumerate(blind_score(ps, ys, 2 / 3)):
                    res[i] += v
                print(f"  fold {f}: Platt a={ca:.3f} b={cb:.3f}; held-out half:")
                for r in table(ps, ys):
                    print("    ", r)
            print("dev, Platt fitted on the other half, threshold 2/3: right/wrong/refused/score", tuple(res))
            print("dev, no recalibration, threshold 2/3:", blind_score(raw, yc, 2 / 3))
        ca, cb = calibrate(raw, yc)
        model["__recal"] = [ca, cb]
        model["__threshold"] = 2 / 3
        json.dump(model, open(a.out, "w"), indent=1)
        print(f"final: logistic on training pools, Platt on {a.cal}: a={ca:.3f} b={cb:.3f}")
        return
    if a.cmd == "cv":
        oof = cross_validate(X, y, keys, a.l2)
        print("out-of-fold calibration (raw):")
        for r in table(oof, y):
            print("  ", r)
        ca, cb = calibrate(oof, y)
        cal = [recal(p, ca, cb) for p in oof]
        print(f"recalibration a={ca:.3f} b={cb:.3f}; out-of-fold after recalibration (fitted on the same"
              f" out-of-fold set, so slightly optimistic):")
        for r in table(cal, y):
            print("  ", r)
        for thr in (0.5, 2 / 3, 0.75):
            print(f"  out-of-fold, raw, threshold {thr:.2f}: right/wrong/refused/score", blind_score(oof, y, thr))
            print(f"  out-of-fold, recalibrated, threshold {thr:.2f}:", blind_score(cal, y, thr))
        model = fit(X, y, a.l2)
        model["__recal"] = [ca, cb]
        model["__threshold"] = 2 / 3
        json.dump(model, open(a.out, "w"), indent=1)
        return
    model = fit(X, y, a.l2)
    ps = [prob(model, g) for g in X]
    print("train: tasks", len(y), "right", int(sum(y)))
    for thr in (0.0, 0.5, 2 / 3, 0.75):
        print(f"  threshold {thr:.2f}: right/wrong/refused/score", blind_score(ps, y, thr))
    for k, v in sorted(model.items(), key=lambda kv: -abs(kv[1]))[:14]:
        print(f"    {k:22} {v:+.3f}")
    if a.eval:
        for ep in a.eval.split(","):
            Xe, ye, _ = dataset(ep, w, sm)
            pe = [prob(model, g) for g in Xe]
            print(ep, "tasks", len(ye), "right if always answering", int(sum(ye)))
            for thr in (0.0, 0.5, 2 / 3, 0.75):
                print(f"  threshold {thr:.2f}: right/wrong/refused/score", blind_score(pe, ye, thr))
    model["__threshold"] = 2 / 3
    json.dump(model, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
