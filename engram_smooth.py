"""Use Qwen4's n-gram memory as a similarity table for n-gram smoothing (no model run).

Finding behind it (engram_readout.py + a check on its saved vectors): two frequent bigram contexts whose
memory vectors (8 bigram heads, 1024 values) are nearest neighbours have next-token distributions with
cosine 0.51, against 0.10 for random pairs. The memory groups contexts that predict alike
(", where" ~ ", which" ~ ", when"; " as a" ~ " as an").

Component: for the context (t_{i-2}, t_{i-1}) of each test position, find the K nearest of 50,000 anchor
contexts (the most frequent bigram contexts in 60M enwiki tokens, the context itself excluded) by cosine
of the memory vectors, and predict  p(y) = sum_j w_j p_corpus(y | anchor_j) / sum_j w_j,  with
w_j = exp((cos_j - cos_1) / tau). Corpus next-token lists keep the top 32 tokens of each anchor.
Control: the same with neighbours from Qwen4's ordinary token embeddings of the two context tokens
(concatenated), so the difference shows what the n-gram memory adds beyond embeddings.

Writes tables/engram_anchor_*.npz (the deployable part), cache/comp_engram_*.npz (per-position
probabilities for lm_tables.py).
"""
import sys, time, os, json
import numpy as np
from common import *
import fastdeq

t0 = time.time()
def log(*a): print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
V = 248320
NA = 50000; KN = 16; TOPN = 32; TAU = 0.05; PCA = 128
hp = json.load(open("cache/engram_hash_params.json"))
m, offs, hv = hp["m"], np.array(hp["offs"], np.int64), np.array(hp["hv"], np.int64)
tab, ttype = raw_tensor(QWEN4_2, "per_layer_token_embd.weight")

tr = np.fromfile("cache/enwiki400m.u32", dtype=np.uint32, count=60_000_000)
ctx = tr[:-1].astype(np.int64) * V + tr[1:]                 # bigram context ending at position i (predicts i+1)
uk, cnt = np.unique(ctx[:-1], return_counts=True)
anchors = uk[np.argsort(-cnt)[:NA]]; anchors.sort()
log("anchors", len(anchors), "min count", int(np.sort(cnt)[-NA]))
# next-token lists for anchors
sel_i = np.searchsorted(anchors, ctx[:-1]); sel_i = np.minimum(sel_i, NA - 1)
hit = anchors[sel_i] == ctx[:-1]
pair = sel_i[hit].astype(np.int64) * V + tr[2:][hit]
del ctx, sel_i, hit
pk, pc = np.unique(pair, return_counts=True)
del pair
pa = pk // V; pn = pk % V
nxt_tok = np.zeros((NA, TOPN), np.int32); nxt_p = np.zeros((NA, TOPN), np.float32)
start = np.searchsorted(pa, np.arange(NA)); end = np.searchsorted(pa, np.arange(NA), side="right")
for a in range(NA):
    s, e = start[a], end[a]
    o = np.argsort(-pc[s:e])[:TOPN]
    tot = pc[s:e].sum()
    nxt_tok[a, :len(o)] = pn[s:e][o]; nxt_p[a, :len(o)] = pc[s:e][o] / tot
log("anchor next-token lists built; mean top-32 mass", float(nxt_p.sum(1).mean()))
del tr

ev = np.fromfile(os.path.join(LM, "tok", "wiki-2026-12.u32"), dtype=np.uint32).astype(np.int64)
pos = np.arange(2, len(ev)); y = ev[2:]
ectx = ev[:-2] * V + ev[1:-1]
uq, einv = np.unique(ectx, return_inverse=True)
log("test contexts", len(uq))


def mem_vectors(keys):
    b = keys // V; c = keys % V
    mix2 = (c * m[0]) ^ (b * m[1])
    rows = np.stack([offs[j] + mix2 % hv[j] for j in range(8)], 1)
    flat = rows.ravel(); o = np.argsort(flat)
    out = np.empty((len(flat), 128), np.float32)
    for s in range(0, len(flat), 200000):
        oo = o[s:s + 200000]
        out[oo] = fastdeq.to_float(np.ascontiguousarray(np.asarray(tab[flat[oo]])), ttype, (len(oo), 128))
    return out.reshape(len(keys), 1024)


def emb_vectors(keys):
    E = None
    b = keys // V; c = keys % V
    u = np.unique(np.concatenate([b, c]))
    Eu = tensor(QWEN4, "token_embd.weight", rows=u)
    Eu = Eu / np.linalg.norm(Eu, axis=1, keepdims=True)
    return np.concatenate([Eu[np.searchsorted(u, b)], Eu[np.searchsorted(u, c)]], 1)


results = {}
for name, fn in [("engram", mem_vectors), ("embed", emb_vectors)]:
    A = fn(anchors); log(name, "anchor vectors", A.shape)
    Q = fn(uq); log(name, "test-context vectors", Q.shape)
    mu = A.mean(0); A -= mu; Q -= mu
    _, _, Vt = np.linalg.svd(A[np.random.default_rng(0).choice(NA, 20000, replace=False)], full_matrices=False)
    Pm = Vt[:PCA].T
    A = A @ Pm; Q = Q @ Pm
    A /= np.linalg.norm(A, axis=1, keepdims=True) + 1e-9; Q /= np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9
    nb = np.zeros((len(uq), KN), np.int32); ns = np.zeros((len(uq), KN), np.float32)
    self_idx = np.searchsorted(anchors, uq); self_idx = np.where(anchors[np.minimum(self_idx, NA - 1)] == uq, self_idx, -1)
    for s in range(0, len(uq), 4096):
        S = Q[s:s + 4096] @ A.T
        si = self_idx[s:s + 4096]
        ok = si >= 0
        S[np.arange(len(S))[ok], si[ok]] = -9
        i, v = topk_rows(S, KN)
        nb[s:s + 4096], ns[s:s + 4096] = i, v
    log(name, "neighbours found")
    # per-position probability of the true next token
    w = np.exp((ns - ns[:, :1]) / TAU)
    p = np.zeros(len(pos))
    nbp = nb[einv]; wp = w[einv]
    for j in range(KN):
        a = nbp[:, j]
        match = (nxt_tok[a] == y[:, None])
        p += wp[:, j] * (nxt_p[a] * match).sum(1)
    p /= wp.sum(1)
    np.savez(f"cache/comp_{name}_smooth.npz", p=p, has=np.ones(len(p), bool))
    np.savez_compressed(f"tables/{name}_anchor_vectors.npz", anchors=anchors, vec=(A * 127).round().astype(np.int8), pca=Pm.astype(np.float16), mu=mu.astype(np.float16))
    log(name, "mean p of true token", float(p.mean()), "share > 0", float((p > 0).mean()))
    # examples
    qv = qwen_vocab()
    ex = []
    for k in range(0, len(uq), max(1, len(uq) // 25)):
        c = uq[k]
        ex.append(decode(qv[c // V]) + "|" + decode(qv[c % V]) + "  ->  " + ", ".join(
            decode(qv[anchors[j] // V]) + "|" + decode(qv[anchors[j] % V]) for j in nb[k][:5]))
    results[name] = {"examples": ex}
np.savez_compressed("tables/engram_anchor_next.npz", anchors=anchors, tok=nxt_tok, p=nxt_p.astype(np.float16))
json.dump(results, open("cache/engram_smooth_examples.json", "w"), indent=1, ensure_ascii=False)
log("done")
