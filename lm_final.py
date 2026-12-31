"""One consistent scoring of every table and component (the numbers quoted in FINDINGS-DEEP.md).

For each candidate, the baseline and the baseline + candidate are fitted with the same buckets:
(trigram context seen in training?) x (bigram context seen?) x (candidate has mass at this position?),
so bucketing alone cannot show up as a gain. EM weights are fitted on the first 80% of the fresh text and
scored once on the last 20%. Reports bits per byte and the change, plus the table's size on disk.
Output: results_lm_final.json and a markdown table on stdout.
"""
import sys, os, json, glob
import numpy as np

V = 248320; W = 100
z = np.load("cache/ngram_eval.npz")
ids = z["ids"].astype(np.int64); p3 = z["p3"]; tb = z["tokbytes"]; cut = int(z["cut"])
pos = np.arange(2, len(ids)); y = ids[2:]; tb_y = tb[2:]
tune = pos < cut; held = pos >= cut
b_ = np.load("cache/lm_baseline_components.npz")
base = np.stack([p3, b_["sbi"], b_["stri"], b_["cache"]], 1)
ctxb = z["ctx_seen"].astype(int) * 2 + z["bi_seen"].astype(int)
stop = np.zeros(V, bool); stop[np.argsort(-np.load("cache/qwen_train_freq.npy"))[:100]] = True


def em(P, bk, iters=80):
    B = bk.max() + 1; K = P.shape[1]; Wt = np.full((B, K), 1.0 / K)
    for _ in range(iters):
        mix = (P * Wt[bk]).sum(1, keepdims=True)
        r = P * Wt[bk] / np.maximum(mix, 1e-300)
        for b in range(B):
            s = bk == b
            if s.any():
                Wt[b] = r[s].mean(0) + 1e-6; Wt[b] /= Wt[b].sum()
    return Wt


def bpb(P, bk, Wt, sel):
    mix = (P[sel] * Wt[bk[sel]]).sum(1)
    return -np.log2(np.maximum(mix, 1e-300)).sum() / tb_y[sel].sum()


def table_component(path, mode):
    t = np.load(path)
    src, dst, w = t["src"].astype(np.int64), t["dst"].astype(np.int64), t["w"].astype(np.float64)
    m = w > 0
    if mode == "bag":
        m &= ~stop[src]
    src, dst, w = src[m], dst[m], w[m]
    keys = src * V + dst; o = np.argsort(keys); keys, w = keys[o], w[o]
    rowsum = np.bincount(src, weights=w, minlength=V)
    if mode == "cur":
        a = ids[1:-1]; qk = a * V + y
        j = np.minimum(np.searchsorted(keys, qk), len(keys) - 1)
        s = np.where(keys[j] == qk, w[j], 0.0); Z = rowsum[a]
    else:
        s = np.zeros(len(pos)); Z = np.zeros(len(pos))
        for lag in range(1, W + 1):
            ii = pos - lag; ok = ii >= 0
            a = np.where(ok, ids[np.maximum(ii, 0)], 0); qk = a * V + y
            j = np.minimum(np.searchsorted(keys, qk), len(keys) - 1)
            s += np.where(ok & (keys[j] == qk), w[j], 0.0); Z += np.where(ok, rowsum[a], 0.0)
    return np.where(Z > 0, s / np.maximum(Z, 1e-30), 0.0), Z > 0


cands = []
for f in sorted(glob.glob("tables/*.npz")):
    t = np.load(f)
    if "src" not in t.files:
        continue
    for mode in ("bag", "cur"):
        cands.append((f"{mode}:{os.path.basename(f)[:-4]}", f, mode))
for f in sorted(glob.glob("cache/comp_*_smooth.npz")):
    cands.append((f"smooth:{os.path.basename(f)[5:-11]}", f, "pre"))

W0 = em(base[tune], ctxb[tune]); b0 = bpb(base, ctxb, W0, held)
out = {"baseline_bpb": b0, "heldout_bytes": int(tb_y[held].sum()), "heldout_tokens": int(held.sum()), "rows": {}}
print(f"baseline (4 context buckets): {b0:.4f} bits/byte on {int(tb_y[held].sum())} held-out bytes\n")
print("| component | size (bytes) | held-out bpb | change vs same-bucket baseline | positions with mass |")
print("|---|---:|---:|---:|---:|")
for name, f, mode in cands:
    if mode == "pre":
        c = np.load(f); p, has = c["p"], c["has"].astype(bool)   # context-only flag (all true); never p > 0, which would leak the target
    else:
        p, has = table_component(f, mode)
    bk = ctxb * 2 + has.astype(int)
    Wb = em(base[tune], bk[tune]); bb = bpb(base, bk, Wb, held)
    P = np.concatenate([base, p[:, None]], 1)
    Wt = em(P[tune], bk[tune]); bt = bpb(P, bk, Wt, held)
    size = os.path.getsize(f)
    out["rows"][name] = {"size": size, "bpb": bt, "baseline_same_buckets": bb, "delta": bt - bb, "coverage": float(has[held].mean())}
    print(f"| {name} | {size:,} | {bt:.4f} | {bt-bb:+.4f} | {has[held].mean():.2f} |", flush=True)
json.dump(out, open("results_lm_final.json", "w"), indent=1)
