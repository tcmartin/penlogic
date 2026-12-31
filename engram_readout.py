"""What does Qwen4's n-gram memory say about the next token? Weights only.

The hash was confirmed by engram_probe.py (rows of frequent real bigrams have larger norms in all 8
bigram heads; trigram heads show a smaller, consistent lift). Here, for frequent bigram contexts
(t_{i-1}, t_i) in 20M enwiki tokens, we fetch the 8 bigram rows and the 8 trigram rows of the actual
most common trigram context, map them through ple_value (2048 -> 2048, the memory's value projection),
and read the result through output.weight. We ignore the per-branch gate, the short convolution, and
everything after layer 1, so this is the memory's *direct* vote only.

Test: for each context, the rank of the empirically most frequent next token among the 12,000-token
subset, against a null where the value vectors are shuffled between contexts.
Also tries ple_key in place of ple_value (keys are compared with the hidden state, values are added).
Output: cache/engram_readout.json
"""
import sys, json, time
import numpy as np
from common import *
import fastdeq

t0 = time.time()
def log(*a): print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
m = [int(x) for x in field(QWEN4, "qwen4exp.ple.layer_multipliers")]
offs = np.array([int(x) for x in field(QWEN4, "qwen4exp.ple.head_offsets")], dtype=np.int64)
hv = np.array([int(x) for x in field(QWEN4, "qwen4exp.ple.head_vocab_sizes")], dtype=np.int64)
json.dump({"m": m, "offs": offs.tolist(), "hv": hv.tolist()}, open("cache/engram_hash_params.json", "w"))
tab, ttype = raw_tensor(QWEN4_2, "per_layer_token_embd.weight")
H = 16
V = 248320


def rows_for(tri):
    a, b, c = (tri[:, j].astype(np.int64) for j in range(3))
    mix2 = (c * m[0]) ^ (b * m[1]); mix3 = mix2 ^ (a * m[2])
    return np.stack([offs[j] + (mix2 if j < 8 else mix3) % hv[j] for j in range(H)], 1)


def fetch(rows):
    flat = rows.ravel(); o = np.argsort(flat)
    v = fastdeq.to_float(np.ascontiguousarray(np.asarray(tab[flat[o]])), ttype, (len(flat), 128))
    out = np.empty_like(v); out[o] = v
    return out.reshape(rows.shape[0], H * 128)


ids = np.fromfile("cache/enwiki400m.u32", dtype=np.uint32, count=20_000_000).astype(np.int64)
q, g, strs = shared_subset(12000)
pos = np.full(V, -1); pos[q] = np.arange(len(q))
# trigram counts -> for each bigram context (b, c) its most common predecessor a and next-token distribution
k4 = ((ids[:-3] * V + ids[1:-2]) * V + ids[2:-1])        # (a, b, c) contexts
nxt = ids[3:]
ctx_bc = ids[1:-2] * V + ids[2:-1]
ub, inv, cnt = np.unique(ctx_bc, return_inverse=True, return_counts=True)
top_ctx = np.argsort(-cnt)[:4000]
sel = np.isin(inv, top_ctx)
log("contexts", len(top_ctx), "occurrences", int(sel.sum()))
# empirical next-token counts per chosen context (restricted to subset targets)
ci = inv[sel]; nt = pos[nxt[sel]]; okn = nt >= 0
remap = np.full(len(ub), -1); remap[top_ctx] = np.arange(len(top_ctx))
C = np.zeros((len(top_ctx), len(q)), np.float32)
np.add.at(C, (remap[ci[okn]], nt[okn]), 1)
# most common predecessor a for each context
a_of = {}
aa = ids[:-3][sel]
for c_, a_ in zip(remap[ci], aa):
    a_of.setdefault(c_, {}).setdefault(a_, 0); a_of[c_][a_] += 1
tri = np.array([[max(a_of[k].items(), key=lambda t: t[1])[0], ub[top_ctx[k]] // V, ub[top_ctx[k]] % V] for k in range(len(top_ctx))])
R = fetch(rows_for(tri))                                 # (n, 2048)
log("rows fetched", R.shape)
Wv = tensor(QWEN4, "blk.1.ple_value.weight")             # (2048, 2048)
Wk = tensor(QWEN4, "blk.1.ple_key.weight")               # (8192, 2048)
U = tensor(QWEN4, "output.weight", rows=np.sort(q))[np.argsort(np.argsort(q))]
U = U - U.mean(0)
log("Wv", Wv.shape, "Wk", Wk.shape)
emp_top = C.argmax(1)
valid = C.sum(1) >= 20
rng = np.random.default_rng(0)
res = {}
for name, Vec in [("value", R @ Wv.T), ("value_bigram_heads_only", np.concatenate([R[:, :1024], np.zeros_like(R[:, 1024:])], 1) @ Wv.T),
                  ("key_branch0", (R @ Wk.T)[:, :2048])]:
    for tag, Vv in [("real", Vec), ("shuffled", Vec[rng.permutation(len(Vec))])]:
        L = Vv @ U.T                                      # (n, 12000)
        t = L[np.arange(len(L)), emp_top]
        rank = (L > t[:, None]).sum(1)
        # also: correlation between logits and log empirical frequency
        res[f"{name}/{tag}"] = {"median_rank_of_top_next": float(np.median(rank[valid])),
                                "hit@10": float((rank[valid] < 10).mean()), "hit@100": float((rank[valid] < 100).mean())}
        log(name, tag, res[f"{name}/{tag}"])
# examples
qv = qwen_vocab()
L = (R @ Wv.T) @ U.T
ex = []
for k in list(range(0, 4000, 100)):
    if not valid[k]:
        continue
    a_, b_, c_ = tri[k]
    ex.append({"context": decode(qv[a_]) + "|" + decode(qv[b_]) + "|" + decode(qv[c_]),
               "engram_top": [strs[j] for j in np.argsort(-L[k])[:8]],
               "corpus_top": [strs[j] for j in np.argsort(-C[k])[:8]]})
res["examples"] = ex
json.dump({"results": res, "n_contexts": int(valid.sum())}, open("cache/engram_readout.json", "w"), indent=1)
np.savez("cache/engram_readout_vectors.npz", tri=tri, R=R.astype(np.float16), C=C)
log("done")
