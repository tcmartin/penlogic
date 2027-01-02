"""Same nearest-context smoothing as engram_smooth.py, with the context vectors taken from other models'
token tables, to compare what each model's token geometry is worth to an n-gram model.

Sources (vector of a bigram context (a, b) = [v(a); v(b)], each row L2-normalised):
  q08_embed       Qwen3.5-0.8B tied embedding (1024)
  glimmer_embed   Glimmer input embedding (6656), Qwen token mapped to Glimmer by identical string
  glimmer_out     Glimmer output head rows (6656), same mapping
  glimmer_pred    Glimmer drafter selector "predecessor" vectors (256), same mapping
Tokens with no identical Glimmer string get a zero vector (their contexts then match on the other token).
Reuses the anchors and their next-token lists from tables/engram_anchor_next.npz.
Output: cache/comp_<source>_smooth.npz
"""
import sys, time, os, json
import numpy as np
from common import *

t0 = time.time()
def log(*a): print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
V = 248320; KN = 16; TAU = 0.05; PCA = 128
z = np.load("tables/engram_anchor_next.npz")
anchors, nxt_tok, nxt_p = z["anchors"], z["tok"], z["p"].astype(np.float32)
NA = len(anchors)
ev = np.fromfile(os.path.join(LM, "tok", "wiki-2026-12.u32"), dtype=np.uint32).astype(np.int64)
y = ev[2:]
uq, einv = np.unique(ev[:-2] * V + ev[1:-1], return_inverse=True)
need = np.unique(np.concatenate([anchors // V, anchors % V, uq // V, uq % V]))
log("tokens needed", len(need))
qv = qwen_vocab()
gv = json.load(open("cache/vocab_glimmer.json"))
gidx = {s: i for i, s in enumerate(gv)}
gmap = np.array([gidx.get(qv[t], -1) for t in need])
log("mapped to Glimmer", float((gmap >= 0).mean()))


def table_rows(path, name, ids):
    ok = ids >= 0
    out = np.zeros((len(ids), 1), np.float32)
    u = np.unique(ids[ok])
    R = tensor(path, name, rows=u)
    out = np.zeros((len(ids), R.shape[1]), np.float32)
    out[ok] = R[np.searchsorted(u, ids[ok])]
    return out


sources = sys.argv[1:] or ["q08_embed", "glimmer_embed", "glimmer_out", "glimmer_pred"]
for src in sources:
    if src == "q08_embed":
        T = tensor(Q08, "token_embd.weight", rows=need)
    elif src == "glimmer_embed":
        T = table_rows(GLIM, "token_embd.weight", gmap)
    elif src == "glimmer_out":
        T = table_rows(GLIM, "output.weight", gmap)
    elif src == "glimmer_pred":
        T = table_rows(DFLASH, "selector_predecessor.weight", gmap)
    if T.shape[1] > 512:   # shrink wide tables to their top ~320 directions (randomized range finder)
        Om = np.random.default_rng(1).standard_normal((T.shape[1], 320)).astype(np.float32)
        Qd, _ = np.linalg.qr(T.T @ (T @ Om))
        T = T @ Qd
    T = T - T[np.linalg.norm(T, axis=1) > 0].mean(0) * (np.linalg.norm(T, axis=1, keepdims=True) > 0)
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9

    def vec(keys):
        return np.concatenate([T[np.searchsorted(need, keys // V)], T[np.searchsorted(need, keys % V)]], 1)
    A = vec(anchors); Q = vec(uq)
    mu = A.mean(0); A -= mu; Q -= mu
    _, _, Vt = np.linalg.svd(A[np.random.default_rng(0).choice(NA, 20000, replace=False)], full_matrices=False)
    Pm = Vt[:PCA].T
    A = A @ Pm; Q = Q @ Pm
    A /= np.linalg.norm(A, axis=1, keepdims=True) + 1e-9; Q /= np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9
    nb = np.zeros((len(uq), KN), np.int32); ns = np.zeros((len(uq), KN), np.float32)
    si_all = np.searchsorted(anchors, uq); si_all = np.where(anchors[np.minimum(si_all, NA - 1)] == uq, si_all, -1)
    for s in range(0, len(uq), 4096):
        S = Q[s:s + 4096] @ A.T
        si = si_all[s:s + 4096]; ok = si >= 0
        S[np.arange(len(S))[ok], si[ok]] = -9
        i, v = topk_rows(S, KN)
        nb[s:s + 4096], ns[s:s + 4096] = i, v
    w = np.exp((ns - ns[:, :1]) / TAU)
    p = np.zeros(len(y)); nbp = nb[einv]; wp = w[einv]
    for j in range(KN):
        a = nbp[:, j]
        p += wp[:, j] * (nxt_p[a] * (nxt_tok[a] == y[:, None])).sum(1)
    p /= wp.sum(1)
    np.savez(f"cache/comp_{src}_smooth.npz", p=p, has=np.ones(len(p), bool))
    log(src, "mean p of true token", float(p.mean()))
log("done")
