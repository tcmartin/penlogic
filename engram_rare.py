"""How trained are the n-gram memory's rows for bigrams of different corpus frequency?
Median row norm of the 8 bigram heads for 4,000 random test-text bigrams, split by their count in 60M
enwiki tokens, against uniformly random rows (2.76-2.78, engram_probe.py). Output: cache/engram_rare.json"""
import json, os
import numpy as np
from common import *
import fastdeq
V = 248320
hp = json.load(open("cache/engram_hash_params.json")); m = hp["m"]; offs = np.array(hp["offs"]); hv = np.array(hp["hv"])
tab, ttype = raw_tensor(QWEN4_2, "per_layer_token_embd.weight")
tr = np.fromfile("cache/enwiki400m.u32", dtype=np.uint32, count=60_000_000).astype(np.int64)
uk, cnt = np.unique(tr[:-1] * V + tr[1:], return_counts=True)
ev = np.fromfile(os.path.join(LM, "tok", "wiki-2026-12.u32"), dtype=np.uint32).astype(np.int64)
keys = np.unique(ev[:-1] * V + ev[1:])
rng = np.random.default_rng(0); keys = rng.choice(keys, 4000, replace=False)
i = np.minimum(np.searchsorted(uk, keys), len(uk) - 1); c = np.where(uk[i] == keys, cnt[i], 0)
b, t = keys // V, keys % V
mix = (t * m[0]) ^ (b * m[1])
rows = np.stack([offs[j] + mix % hv[j] for j in range(8)], 1)
flat = rows.ravel(); o = np.argsort(flat)
v = fastdeq.to_float(np.ascontiguousarray(np.asarray(tab[flat[o]])), ttype, (len(flat), 128))
nrm = np.empty(len(flat)); nrm[o] = np.linalg.norm(v, axis=1); nrm = nrm.reshape(-1, 8).mean(1)
out = {}
for lo, hi in [(0, 0), (1, 9), (10, 99), (100, 999), (1000, 10**12)]:
    s = (c >= lo) & (c <= hi)
    out[f"{lo}-{hi}"] = {"n": int(s.sum()), "median_norm": float(np.median(nrm[s])) if s.any() else None}
print(out); json.dump(out, open("cache/engram_rare.json", "w"), indent=1)
