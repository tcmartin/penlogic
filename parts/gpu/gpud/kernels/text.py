"""(e) Counting and hashing for n-gram tables, and BM25 scoring for retrieval.

text.ngram_counts: exact counts of (context, next byte) for one context length k over a byte buffer. The context
hash is the byte LM's (nonneural-lm/ngram hashlm.rs): h = Σ (t[i-k+j] + 1)·B^(k-1-j) mod 2^64 with
B = 0x100000001b3, then mix(h, k). Counts are exact (sort and run-length), unlike hashlm's lossy slots, so a
consumer can build any table from them (top-n continuations per slot, pruning, merging across chunks).

text.bm25: Okapi BM25 scores of many queries against a block of documents given as a sparse term-count matrix.
"""
import numpy as np
import torch

from ..registry import kernel

B = 0x100000001b3
M1 = 0xff51afd7ed558ccd - (1 << 64)
M2 = 0xc4ceb9fe1a85ec53 - (1 << 64)
GOLD = 0x9E3779B97F4A7C15 - (1 << 64)


def _srl(x, k):
    return (x >> k) & ((1 << (64 - k)) - 1)


def _mix_t(h, k):
    kg = (k * (GOLD % (1 << 64))) % (1 << 64)
    if kg >= 1 << 63:
        kg -= 1 << 64
    x = h ^ kg
    x = x ^ _srl(x, 33)
    x = x * M1
    x = x ^ _srl(x, 33)
    x = x * M2
    return x ^ _srl(x, 33)


def _to_i64(u):
    return u - (1 << 64) if u >= 1 << 63 else u


@kernel("text.ngram_counts")
def ngram_counts(ctx, p, data):
    """Exact (context, next byte) counts for context length k (params k) over bytes data [n] (uint8).
    returns keys int64 [m] (mix(h, k) of the context, as uint64 bits), next byte uint8 [m], counts int64 [m],
    sorted by (key, byte). Positions i >= k only, as in hashlm."""
    k = int(p["k"])
    dev = ctx.device
    n = len(data)
    data = np.asarray(data, np.uint8)
    # h_i = Σ_{j<k} t[i-k+j]·B^(k-1-j): k multiply-adds over shifted views (wrapping int64)
    m = n - k
    if m <= 0:
        z = np.zeros(0, np.int64)
        return {}, [z, np.zeros(0, np.uint8), z]
    Bp = [1]
    for _ in range(k):
        Bp.append(_to_i64((Bp[-1] * B) % (1 << 64)))
    parts = []

    def body(s, e):
        t = ctx.t(data[s:e + k].astype(np.int64)) + 1
        h = torch.zeros(e - s, dtype=torch.long, device=dev)
        for j in range(k):
            h = h + t[j:j + e - s] * Bp[k - 1 - j]
        key = _mix_t(h, k)
        comb = torch.stack([key, t[k:] - 1], 1)
        u, cnt = torch.unique(comb, dim=0, return_counts=True)
        parts.append((ctx.np(u), ctx.np(cnt)))
        ctx.occupancy(e - s, e - s)
    ctx.run_chunks(m, body, est=8 * 24)
    # merge the chunks' sorted counts on the host (the merged table can be far larger than the GPU pool)
    if len(parts) == 1:
        u, c = parts[0]
    else:
        u = np.concatenate([q[0] for q in parts]); c = np.concatenate([q[1] for q in parts])
        u, inv = np.unique(u, axis=0, return_inverse=True)
        c = np.bincount(inv.ravel(), weights=c, minlength=len(u)).astype(np.int64)
    ctx.items += m
    ctx.notes["chunks_merged"] = len(parts)
    return {}, [u[:, 0].copy(), u[:, 1].astype(np.uint8), c.astype(np.int64)]


@kernel("text.bm25")
def bm25(ctx, p, indptr, indices, tf, qptr, qterms, idf):
    """BM25 scores of Q queries against D documents. Documents: CSR (indptr [D+1], term ids, term counts);
    queries: CSR over term ids (qptr [Q+1], qterms); idf [V]. params k1 (1.2), b (0.75), topk (10), avgdl
    (default: mean document length here). returns top-k doc ids [Q, topk] and scores [Q, topk]."""
    dev = ctx.device
    k1, b = float(p.get("k1", 1.2)), float(p.get("b", 0.75))
    topk = int(p.get("topk", 10))
    indptr = np.asarray(indptr, np.int64)
    D = len(indptr) - 1
    V = len(idf)
    dl = np.diff(indptr).astype(np.float64) if p.get("lengths_from", "terms") == "terms" else None
    tf_t = ctx.t(np.asarray(tf, np.float32))
    doc_of = ctx.t(np.repeat(np.arange(D), np.diff(indptr)))
    dlen = torch.zeros(D, dtype=torch.float32, device=dev).index_add_(0, doc_of, tf_t)
    avgdl = float(p.get("avgdl", float(dlen.mean())))
    w = ctx.t(np.asarray(idf, np.float32))[ctx.t(np.asarray(indices, np.int64))] * tf_t * (k1 + 1) / \
        (tf_t + k1 * (1 - b + b * dlen[doc_of] / avgdl))
    W = torch.sparse_coo_tensor(torch.stack([doc_of, ctx.t(np.asarray(indices, np.int64))]), w, (D, V)).coalesce().to_sparse_csr()
    qptr = np.asarray(qptr, np.int64)
    Q = len(qptr) - 1
    qi = ctx.t(np.repeat(np.arange(Q), np.diff(qptr)))
    qv = torch.ones(len(qi), dtype=torch.float32, device=dev)
    tops_i, tops_s = [], []
    qt = ctx.t(np.asarray(qterms, np.int64))

    def body(s, e):
        m = (qi >= s) & (qi < e)
        Qd = torch.zeros(V, e - s, dtype=torch.float32, device=dev)
        Qd.index_put_((qt[m], qi[m] - s), qv[m], accumulate=True)
        S = (W @ Qd).T                      # [q, D]
        v, i = torch.topk(S, min(topk, D), dim=1)
        tops_i.append(ctx.np(i)); tops_s.append(ctx.np(v))
    ctx.run_chunks(Q, body, est=(D + V) * 4 * 3)
    ctx.items += Q * D
    return {}, [np.concatenate(tops_i), np.concatenate(tops_s)]
