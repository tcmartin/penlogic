"""Baseline token model for the table experiment: interpolated Kneser-Ney trigram on WikiText-103 train
(Qwen3.5 tokens), evaluated on data/fresh/wiki-2026-12.txt (tok/wiki-2026-12.u32).

Writes cache/ngram_eval.npz with, for every position of the fresh file, the trigram probability of the
actual next token, plus the token ids and the byte length of each token (for bits per byte).
The tune slice is the first 80% of tokens, the held-out slice the last 20%. Nothing here is fitted on either.
"""
import os, time
import numpy as np
from common import LM, qwen_vocab, _U2B

t0 = time.time()
V = 248320
D = 0.75


def log(*a):
    print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)


ev = np.fromfile(os.path.join(LM, "tok", "wiki-2026-12.u32"), dtype=np.uint32).astype(np.int64)
import sys
train_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(LM, "tok", "train.u32")
tr = np.fromfile(train_path, dtype=np.uint32)
log("train", len(tr), "eval", len(ev))

# Only keep train trigrams whose first two tokens form a bigram that occurs in the eval file, plus all
# bigram/unigram statistics needed for the lower orders. This keeps memory small.
ev_bi = np.unique(ev[:-1] * V + ev[1:])
u = tr[:-2].astype(np.int64); v = tr[1:-1].astype(np.int64); w = tr[2:].astype(np.int64)
bi_uv = u * V + v
m = np.isin(bi_uv, ev_bi)
log("trigrams with eval context", int(m.sum()))
tri = np.unique((bi_uv[m] * V + w[m]).astype(np.uint64), return_counts=True)
del m, bi_uv
tri_keys, tri_c = tri
tri_ctx = (tri_keys // np.uint64(V)).astype(np.int64)
ctx_keys, ctx_start = np.unique(tri_ctx, return_index=True)
ctx_tot = np.add.reduceat(tri_c, ctx_start)
ctx_types = np.diff(np.append(ctx_start, len(tri_ctx)))
log("trigram types", len(tri_keys), "contexts", len(ctx_keys))

# Bigram continuation counts N1+(. v w) over the whole train set
all_tri = np.unique(u * V * V + v * V + w)   # distinct trigram types, int64 fits (V^3 < 2^63)
log("distinct trigram types (all)", len(all_tri))
del u, v, w
mid = all_tri % (V * V)                       # (v, w) of each distinct trigram
bi_keys, bi_cont = np.unique(mid, return_counts=True)   # N1+(. v w)
del all_tri, mid
bctx = bi_keys // V
bctx_keys, bctx_start = np.unique(bctx, return_index=True)
bctx_tot = np.add.reduceat(bi_cont, bctx_start)
bctx_types = np.diff(np.append(bctx_start, len(bctx)))
# Unigram continuation N1+(. w) over distinct bigram types
uni_cont = np.bincount(bi_keys % V, minlength=V).astype(np.float64)
p1 = (uni_cont + 0.5) / (uni_cont.sum() + 0.5 * V)
log("bigram types", len(bi_keys))


def lookup(keys, q):
    i = np.searchsorted(keys, q)
    i = np.minimum(i, len(keys) - 1)
    return i, keys[i] == q


x2, x1, y = ev[:-2], ev[1:-1], ev[2:]
# bigram level
bk = x1 * V + y
i, ok = lookup(bi_keys, bk); c_vw = np.where(ok, bi_cont[i], 0)
j, okc = lookup(bctx_keys, x1); tot = np.where(okc, bctx_tot[j], 0); typ = np.where(okc, bctx_types[j], 0)
p2 = np.where(tot > 0, np.maximum(c_vw - D, 0) / np.maximum(tot, 1) + D * typ / np.maximum(tot, 1) * p1[y], p1[y])
# trigram level
tk = ((x2 * V + x1) * V + y).astype(np.uint64)
i, ok = lookup(tri_keys, tk); c3 = np.where(ok, tri_c[i], 0)
j, okc = lookup(ctx_keys, x2 * V + x1); tot3 = np.where(okc, ctx_tot[j], 0); typ3 = np.where(okc, ctx_types[j], 0)
p3 = np.where(tot3 > 0, np.maximum(c3 - D, 0) / np.maximum(tot3, 1) + D * typ3 / np.maximum(tot3, 1) * p2, p2)

qv = qwen_vocab()
nbytes = np.array([len(bytes(_U2B.get(ch, 63) for ch in s)) if s else 0 for s in qv], dtype=np.int32)
tb = nbytes[ev]
pos = np.arange(2, len(ev))
cut = int(0.8 * len(ev))
for name, sl in [("tune", pos < cut), ("heldout", pos >= cut)]:
    bits = -np.log2(p3[sl]).sum()
    log(name, "tokens", int(sl.sum()), "bits/token", round(bits / sl.sum(), 4), "bits/byte", round(bits / tb[2:][sl].sum(), 4),
        "| bigram-only bits/byte", round(-np.log2(p2[sl]).sum() / tb[2:][sl].sum(), 4))
np.savez(sys.argv[2] if len(sys.argv) > 2 else "cache/ngram_eval.npz", ids=ev, p3=p3, p2=p2, ctx_seen=(tot3 > 0), bi_seen=(tot > 0), tokbytes=tb, cut=cut)
log("done")
