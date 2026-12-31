"""Check the n-gram memory hash against a tokenizer-compression alternative: if the model hashed
normalised ("compressed") token ids, raw-id hashing would only line up for low token ids.
Split the 20,000 most frequent enwiki bigrams by their largest token id and compare row norms with
random rows (2.76-2.78). Output: cache/engram_idcheck.json"""
import json
import numpy as np
from common import *
import fastdeq
V = 248320
hp = json.load(open("cache/engram_hash_params.json")); m = hp["m"]; offs = np.array(hp["offs"]); hv = np.array(hp["hv"])
tab, ttype = raw_tensor(QWEN4_2, "per_layer_token_embd.weight")
tr = np.fromfile("cache/enwiki400m.u32", dtype=np.uint32, count=30_000_000).astype(np.int64)
uk, cnt = np.unique(tr[:-1] * V + tr[1:], return_counts=True)
top = uk[np.argsort(-cnt)[:20000]]
b, t = top // V, top % V
mix = (t * m[0]) ^ (b * m[1])
rows = np.stack([offs[j] + mix % hv[j] for j in range(8)], 1)
flat = rows.ravel(); o = np.argsort(flat)
v = fastdeq.to_float(np.ascontiguousarray(np.asarray(tab[flat[o]])), ttype, (len(flat), 128))
nrm = np.empty(len(flat)); nrm[o] = np.linalg.norm(v, axis=1); nrm = nrm.reshape(-1, 8).mean(1)
mx = np.maximum(b, t); rank = np.arange(len(top))
out = {}
for lo, hi in [(0, 999), (1000, 9999), (10000, 49999), (50000, 248320)]:
    for rlo, rhi in [(0, 2000), (2000, 20000)]:
        s = (mx >= lo) & (mx <= hi) & (rank >= rlo) & (rank < rhi)
        out[f"max id {lo}-{hi}, freq rank {rlo}-{rhi}"] = {"n": int(s.sum()), "median_norm": float(np.median(nrm[s])) if s.any() else None}
for k, v_ in out.items(): print(k, v_)
json.dump(out, open("cache/engram_idcheck.json", "w"), indent=1)
