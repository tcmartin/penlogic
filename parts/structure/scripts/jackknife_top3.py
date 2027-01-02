"""5-fold jackknifed tagger output on train, with the top-3 candidates for joint parsing.
Writes train_tags.json (top-1) and train_top3.json next to the tagger."""
import sys, time, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from nnstruct import conllu
from nnstruct.config import models_dir, corpus
from nnstruct.tagger import Tagger
from nnstruct.perceptron import Table, lib, ptr
t0 = time.time()
log = lambda m: print("%7.1fs %s" % (time.time() - t0, m), flush=True)
train = conllu.load(corpus(), "train")
base = Tagger.load(os.path.join(models_dir(), "tagger"))
S, starts = base._prep(train); gold = base._gold(train)
K = base.K; nc = len(base.classes); ns = len(starts) - 1
fold = np.arange(ns) % 5
out = np.zeros(len(S), np.int32); top = np.full(3 * len(S), -1, np.int32)
rng = np.random.RandomState(7)
for k in range(5):
    tr = np.flatnonzero(fold != k).astype(np.int32); te = np.flatnonzero(fold == k).astype(np.int32)
    pred = np.zeros(len(S), np.int32)
    t1 = Table(base.bits, nc)
    for ep in range(6):
        rng.shuffle(tr)
        lib.tagger_pass(ptr(t1.w), ptr(t1.u), ptr(t1.c), t1.mask, nc, ptr(S), K, ptr(starts), ptr(tr), len(tr), ptr(gold), ptr(pred), None, 0, None)
    w1 = t1.averaged(); del t1
    R = np.zeros(len(S), np.int32); c = np.ones(1, np.int64)
    lib.tagger_pass(ptr(w1), None, ptr(c), (1 << base.bits) - 1, nc, ptr(S), K, ptr(starts), None, ns, None, ptr(R), None, 0, None)
    t2 = Table(base.bits, nc)
    for ep in range(6):
        rng.shuffle(tr)
        lib.tagger_pass(ptr(t2.w), ptr(t2.u), ptr(t2.c), t2.mask, nc, ptr(S), K, ptr(starts), ptr(tr), len(tr), ptr(gold), ptr(pred), ptr(R), 1, None)
    w2 = t2.averaged(); del t2
    T3 = np.zeros(3 * len(S), np.int32)
    lib.tagger_top3(ptr(w2), (1 << base.bits) - 1, nc, ptr(S), K, ptr(starts), ns, ptr(R), 1, ptr(T3), float(getattr(base, "margin", 8.0)))
    m = np.concatenate([np.arange(starts[i], starts[i + 1]) for i in te])
    out[m] = T3[3 * m]
    for j in range(3):
        top[3 * m + j] = T3[3 * m + j]
    in3 = np.mean([gold[t] in T3[3 * t:3 * t + 3] for t in m])
    log("fold %d held-out top1 %.4f in-top3 %.4f mean cands %.2f" % (k, (out[m] == gold[m]).mean(), in3, (T3[3 * m.repeat(3) + np.tile([0, 1, 2], len(m))] >= 0).mean() * 3))
tags = [[base.classes[x] for x in out[starts[i]:starts[i + 1]]] for i in range(ns)]
c3 = [[[base.classes[x] if x >= 0 else None for x in top[3 * t:3 * t + 3]] for t in range(starts[i], starts[i + 1])] for i in range(ns)]
json.dump(tags, open(os.path.join(models_dir(), "train_tags.json"), "w"))
json.dump(c3, open(os.path.join(models_dir(), "train_top3.json"), "w"))
log("overall top1 %.4f" % (out == gold).mean())
