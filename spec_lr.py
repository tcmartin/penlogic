"""Logistic-regression version of the phrase -> property model (compare with the
naive-Bayes table in specs.py). Fitted with numpy (project venv) on the mined
reference profiles; the weights are plain JSON, so answering needs no numpy.

usage: .venv/bin/python spec_lr.py cv      5-fold AUC, LR vs naive Bayes
       .venv/bin/python spec_lr.py fit     -> data/spec_lr.json
"""
import json
import os
import random
import sys

import numpy as np

import specs
import verify

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "spec_lr.json")


def design(rows, vocab):
    X = np.zeros((len(rows), len(vocab)))
    for i, r in enumerate(rows):
        for w in r["words"]:
            j = vocab.get(w)
            if j is not None:
                X[i, j] = 1.0
    return X


def fit_prop(X, y, l2=1.0, iters=300):
    n, d = X.shape
    w = np.zeros(d)
    p0 = (y.sum() + 0.5) / (n + 1)
    b = np.log(p0 / (1 - p0))
    lr = 0.5
    for _ in range(iters):
        z = X @ w + b
        p = 1 / (1 + np.exp(-z))
        g = X.T @ (p - y) / n + l2 * w / n
        gb = (p - y).mean()
        w -= lr * g * 4
        b -= lr * gb
    return w, b


def vocab_of(rows, min_count=2):
    cnt = {}
    for r in rows:
        for w in r["words"]:
            cnt[w] = cnt.get(w, 0) + 1
    return {w: i for i, w in enumerate(sorted(w for w, c in cnt.items() if c >= min_count))}


def cv(l2=1.0):
    rows = [json.loads(l) for l in open(specs.DATA_FILE)]
    idx = list(range(len(rows)))
    random.Random(0).shuffle(idx)
    fold = {i: k % 5 for k, i in enumerate(idx)}
    res_lr, res_nb = {}, {}
    for f in range(5):
        tr = [rows[i] for i in range(len(rows)) if fold[i] != f]
        te = [rows[i] for i in range(len(rows)) if fold[i] == f]
        nb = specs.SpecModel(tr)
        vocab = vocab_of(tr)
        Xtr, Xte = design(tr, vocab), design(te, vocab)
        for p in verify.PROPS:
            ytr = [(i, r["holds"][p]) for i, r in enumerate(tr) if p in r["holds"]]
            yte = [(i, r["holds"][p]) for i, r in enumerate(te) if p in r["holds"]]
            if len(ytr) < 20 or not yte:
                continue
            ii = [i for i, _ in ytr]
            w, b = fit_prop(Xtr[ii], np.array([float(v) for _, v in ytr]), l2)
            for i, v in yte:
                s = float(Xte[i] @ w + b)
                res_lr.setdefault(p, []).append((s, v))
                res_nb.setdefault(p, []).append((nb.prob(p, set(te[i]["words"])), v))
    print(f"{'property':14} {'n':>5} {'NB AUC':>7} {'LR AUC':>7}")
    tot = []
    for p in verify.PROPS:
        if p in res_lr:
            a1, a2 = specs.auc(res_nb[p]), specs.auc(res_lr[p])
            if a1 is not None and a2 is not None:
                tot.append((len(res_lr[p]), a1, a2))
            print(f"{p:14} {len(res_lr[p]):5d} {a1 if a1 is None else round(a1, 3)!s:>7} {a2 if a2 is None else round(a2, 3)!s:>7}")
    n = sum(t[0] for t in tot)
    print("weighted mean AUC: NB", round(sum(t[0] * t[1] for t in tot) / n, 3), "LR", round(sum(t[0] * t[2] for t in tot) / n, 3))


def fit_all(l2=1.0):
    rows = [json.loads(l) for l in open(specs.DATA_FILE)]
    vocab = vocab_of(rows)
    X = design(rows, vocab)
    inv = {i: w for w, i in vocab.items()}
    out = {}
    for p in verify.PROPS:
        ys = [(i, r["holds"][p]) for i, r in enumerate(rows) if p in r["holds"]]
        if len(ys) < 20:
            continue
        ii = [i for i, _ in ys]
        w, b = fit_prop(X[ii], np.array([float(v) for _, v in ys]), l2)
        out[p] = {"b": float(b), "w": {inv[j]: round(float(w[j]), 4) for j in range(len(w)) if abs(w[j]) > 1e-3}}
    json.dump(out, open(OUT, "w"))
    print("wrote", OUT, len(out), "properties")


if __name__ == "__main__":
    l2 = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    cv(l2) if sys.argv[1] == "cv" else fit_all(l2)
