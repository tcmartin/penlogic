"""Re-score a precomputed component with mixture weights fitted per context bucket:
(trigram context seen in training?) x (bigram context seen?) x (component has mass?). Tune on the first 80%,
score the last 20%. Usage: lm_buckets.py cache/comp_X.npz [...]"""
import sys, json, os
import numpy as np
files = sys.argv[1:]
z = np.load("cache/ngram_eval.npz")
ids = z["ids"]; p3 = z["p3"]; tb = z["tokbytes"]; cut = int(z["cut"])
pos = np.arange(2, len(ids)); tb_y = tb[2:]
tune = pos < cut; held = pos >= cut
b_ = np.load("cache/lm_baseline_components.npz"); sbi, stri, cch = b_["sbi"], b_["stri"], b_["cache"]
cs, bs = z["ctx_seen"], z["bi_seen"]


def em(P, buckets, iters=60):
    B = buckets.max() + 1; K = P.shape[1]
    Wt = np.full((B, K), 1.0 / K)
    for _ in range(iters):
        mix = (P * Wt[buckets]).sum(1, keepdims=True)
        r = P * Wt[buckets] / np.maximum(mix, 1e-300)
        for bb in range(B):
            sel = buckets == bb
            if sel.any():
                Wt[bb] = r[sel].mean(0) + 1e-6
                Wt[bb] /= Wt[bb].sum()
    return Wt


def score(P, buckets, Wt, sel):
    mix = (P[sel] * Wt[buckets[sel]]).sum(1)
    bits = -np.log2(np.maximum(mix, 1e-300)).sum()
    return bits / tb_y[sel].sum(), bits / sel.sum()
base = np.stack([p3, sbi, stri, cch], 1)
bk0 = cs.astype(int) * 2 + bs.astype(int)
W0 = em(base[tune], bk0[tune]); b0, _ = score(base, bk0, W0, held)
print(f"baseline with 4 buckets: held-out {b0:.4f} bpb")
out = {"baseline_bucketed": b0}
for f in files:
    c = np.load(f); p, has = c["p"], c["has"]
    P = np.concatenate([base, p[:, None]], 1)
    bk = bk0 * 2 + has.astype(int)   # context-only flag; an earlier version used p > 0, which leaks the target
    W = em(P[tune], bk[tune]); hb, _ = score(P, bk, W, held)
    # where does it help? per-bucket held-out bits change
    mix0 = (base * W0[bk0]).sum(1); mix1 = (P * W[bk]).sum(1)
    d = {}
    for b in range(4):
        s = held & (bk0 == b)
        d[["unseen ctx, unseen bigram", "unseen ctx, seen bigram", "seen ctx, unseen bigram", "seen trigram ctx"][b]] = {
            "share": float(s.sum() / held.sum()), "bits_saved_per_token": float((np.log2(mix1[s]) - np.log2(mix0[s])).mean()) if s.any() else 0}
    print(f"{os.path.basename(f)}: held-out {hb:.4f} bpb (delta {hb-b0:+.4f}); weights by bucket {np.round(W[:, -1], 3).tolist()}")
    for k, v in d.items(): print("   ", k, v)
    out[os.path.basename(f)] = {"heldout_bpb": hb, "delta": hb - b0, "by_bucket": d, "weights": W.tolist()}
old = json.load(open("results_lm_buckets.json")) if os.path.exists("results_lm_buckets.json") else {}
old.update(out); json.dump(old, open("results_lm_buckets.json", "w"), indent=1)
