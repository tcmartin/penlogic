"""Does a table read from model weights help a non-neural token model?

Test text: data/fresh/wiki-2026-12.txt as Qwen3.5 tokens. Mixture weights are fitted by EM on the first
80% of tokens (tune) and scored once on the last 20% (held-out). Components see only the past.

Baseline components:
  kn3     interpolated Kneser-Ney trigram trained on 400 MB of older English Wikipedia (ngram_tok.py)
  sbi     bigram counted online from the test stream so far
  stri    trigram counted online from the test stream so far
  cache   unigram over the last 400 tokens
Table components (each table maps a source token a to up to k target tokens b with weights):
  bag:<t>  s(b) = sum over the last W tokens a (excluding the 100 most frequent tokens) of T[a, b]
  cur:<t>  s(b) = T[t_{i-1}, b]
Each table component is normalised over its own mass; when it has no mass its probability is 0, and the
EM weights are fitted per bucket (has mass / no mass), so an empty table costs nothing.

Usage: lm_tables.py ngram_eval.npz table1.npz [table2.npz ...]
A table file holds src (int32), dst (int32), w (float32) on Qwen token ids.
"""
import sys, os, json, time
import numpy as np

t0 = time.time()
V = 248320
W = 100


def log(*a):
    print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)


z = np.load(sys.argv[1])
ids = z["ids"].astype(np.int64); p3 = z["p3"]; tb = z["tokbytes"]; cut = int(z["cut"])
n = len(ids)
pos = np.arange(2, n)
y = ids[2:]
tb_y = tb[2:]
tune = pos < cut; held = pos >= cut


def online_ngram(order):
    """p(y_i | previous order-1 tokens) from counts of the stream before i (0 when the context is unseen)."""
    cnt, ctx = {}, {}
    out = np.zeros(len(pos))
    for k, i in enumerate(pos):
        c = tuple(ids[i - order + 1:i])
        cc = ctx.get(c, 0)
        if cc:
            out[k] = cnt.get(c + (ids[i],), 0) / cc
        ctx[c] = cc + 1
        key = c + (ids[i],)
        cnt[key] = cnt.get(key, 0) + 1
    return out


def recency_cache(win=400):
    out = np.zeros(len(pos))
    from collections import Counter
    c = Counter(ids[max(0, 2 - win):2].tolist())
    for k, i in enumerate(pos):
        out[k] = c.get(ids[i], 0) / min(i, win)
        c[ids[i]] += 1
        if i - win >= 0:
            c[ids[i - win]] -= 1
    return out


cache_path = "cache/lm_baseline_components.npz"
if os.path.exists(cache_path) and os.path.getmtime(cache_path) > os.path.getmtime(sys.argv[1]):
    b = np.load(cache_path); sbi, stri, cch = b["sbi"], b["stri"], b["cache"]
else:
    sbi = online_ngram(2); stri = online_ngram(3); cch = recency_cache()
    np.savez(cache_path, sbi=sbi, stri=stri, cache=cch)
log("baseline components ready")

freq = np.bincount(ids[:cut], minlength=V)
stop = np.zeros(V, bool)
trainfreq = np.load("cache/qwen_train_freq.npy")
stop[np.argsort(-trainfreq)[:100]] = True


def table_component(path, mode):
    t = np.load(path)
    src, dst, w = t["src"].astype(np.int64), t["dst"].astype(np.int64), t["w"].astype(np.float64)
    keep = w > 0
    src, dst, w = src[keep], dst[keep], w[keep]
    if mode == "bag":
        m = ~stop[src]; src, dst, w = src[m], dst[m], w[m]
    keys = src * V + dst
    o = np.argsort(keys); keys, w = keys[o], w[o]
    rowsum = np.bincount(src, weights=w, minlength=V)
    if mode == "cur":
        a = ids[1:-1]
        q = a * V + y
        j = np.minimum(np.searchsorted(keys, q), len(keys) - 1)
        s = np.where(keys[j] == q, w[j], 0.0)
        Z = rowsum[a]
    else:
        s = np.zeros(len(pos)); Z = np.zeros(len(pos))
        for lag in range(1, W + 1):
            ii = pos - lag
            ok = ii >= 0
            a = np.where(ok, ids[np.maximum(ii, 0)], 0)
            q = a * V + y
            j = np.minimum(np.searchsorted(keys, q), len(keys) - 1)
            s += np.where(ok & (keys[j] == q), w[j], 0.0)
            Z += np.where(ok, rowsum[a], 0.0)
    p = np.where(Z > 0, s / np.maximum(Z, 1e-30), 0.0)
    return p, Z > 0


def em(P, buckets, iters=60):
    """P: (N, K) component probabilities of the true token; buckets: (N,) int. Returns weights (B, K)."""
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
bucket0 = np.zeros(len(pos), int)
Wb = em(base[tune], bucket0[tune])
bb, bt = score(base, bucket0, Wb, held)
tb_, tt_ = score(base, bucket0, Wb, tune)
results = {"baseline": {"heldout_bpb": bb, "heldout_bits_per_token": bt, "tune_bpb": tb_, "weights": Wb.tolist()}}
log(f"baseline: held-out {bb:.4f} bits/byte ({bt:.3f} bits/token), tune {tb_:.4f}; weights {np.round(Wb, 3).tolist()}")
log(f"held-out bytes {int(tb_y[held].sum())}, tokens {int(held.sum())}")

all_tabs = []
for path in sys.argv[2:]:
    name = os.path.basename(path).replace(".npz", "")
    size = os.path.getsize(path)
    modes = ("pre",) if os.path.basename(path).startswith("comp_") else ("bag", "cur")
    for mode in modes:
        if mode == "pre":
            zz = np.load(path); p, has = zz["p"], zz["has"]
        else:
            p, has = table_component(path, mode)
        P = np.concatenate([base, p[:, None]], 1)
        bk = has.astype(int)
        Wt = em(P[tune], bk[tune])
        hb, ht = score(P, bk, Wt, held)
        cov = float(has[held].mean())
        hit = float((p[held] > 0).mean())
        results[f"{mode}:{name}"] = {"heldout_bpb": hb, "delta_bpb": hb - bb, "coverage": cov, "target_hit": hit,
                                     "table_bytes": size, "weights": Wt.tolist()}
        log(f"{mode}:{name:40s} held-out {hb:.4f} bpb (delta {hb-bb:+.4f}) coverage {cov:.2f} hit {hit:.3f} size {size}")
        all_tabs.append((f"{mode}:{name}", p, has))
old = json.load(open("results_lm_tables.json")) if os.path.exists("results_lm_tables.json") else {}
old.update(results)
json.dump(old, open("results_lm_tables.json", "w"), indent=1)
log("done")
