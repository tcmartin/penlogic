"""Qwen4-35B-A3B carries a hashed n-gram memory (an "Engram"-style table, GGUF name per_layer_token_embd,
160,003,584 rows x 128, read at layer 1). This script tests a guess at its hash function from the weights alone:

  for the n-gram ending at token t_i (n = 2, 3), mix = (t_i*m0) XOR (t_{i-1}*m1) [XOR (t_{i-2}*m2)]
  row of head j = head_offsets[j] + mix mod head_vocab_sizes[j]
  heads 0-7 for bigrams, heads 8-15 for trigrams; m = qwen4exp.ple.layer_multipliers; raw token ids.

Evidence: rows hit by frequent real n-grams should look trained (different norms) compared with rows
hit by random token pairs. If the guess holds, the script then reads the direct effect of each n-gram's
memory on the next-token logits:  W_U . W_value . concat(rows) (ignoring gates, the short conv and the
hyper-connection mixing; see FINDINGS-DEEP.md).
"""
import sys, time, json
import numpy as np
from common import *

t0 = time.time()
if os.path.exists("cache/engram_hash_test.json") and "--force" not in sys.argv:
    sys.exit(0)
def log(*a): print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)

m = [int(x) for x in field(QWEN4, "qwen4exp.ple.layer_multipliers")]
offs = np.array([int(x) for x in field(QWEN4, "qwen4exp.ple.head_offsets")], dtype=np.int64)
hv = np.array([int(x) for x in field(QWEN4, "qwen4exp.ple.head_vocab_sizes")], dtype=np.int64)
log("multipliers", m, "heads", len(offs), "offsets", offs[:3], "sizes", hv[:3], "last off+size", offs[-1] + hv[-1])
for k in ("qwen4exp.ple.ngram_size", "qwen4exp.ple.heads_per_ngram", "qwen4exp.ple.layers", "qwen4exp.ple.eos_token_id"):
    log(k, field(QWEN4, k))
tab, ttype = raw_tensor(QWEN4_2, "per_layer_token_embd.weight")
log("table", tab.shape, ttype.name)
H = len(offs); hpn = H // 2


def rows_for(ngrams):
    """ngrams: (k, 3) array of (t_{i-2}, t_{i-1}, t_i); returns (k, H) row indices."""
    a, b, c = (ngrams[:, j].astype(np.int64) for j in range(3))
    mix2 = (c * m[0]) ^ (b * m[1])
    mix3 = mix2 ^ (a * m[2])
    out = np.zeros((len(ngrams), H), np.int64)
    for j in range(H):
        mix = mix2 if j < hpn else mix3
        out[:, j] = offs[j] + mix % hv[j]
    return out


def fetch(rows):
    flat = rows.ravel()
    o = np.argsort(flat)
    r = np.asarray(tab[flat[o]])
    import fastdeq
    v = fastdeq.to_float(np.ascontiguousarray(r), ttype, (len(flat), 128))
    out = np.empty_like(v); out[o] = v
    return out.reshape(rows.shape + (128,))


# frequent real trigrams from enwiki tokens vs. random triples
tr = np.fromfile("cache/enwiki400m.u32", dtype=np.uint32, count=20_000_000).astype(np.int64)
V = 248320
keys = (tr[:-2] * V + tr[1:-1]) * V + tr[2:]
uk, cnt = np.unique(keys, return_counts=True)
top = uk[np.argsort(-cnt)[:3000]]
real = np.stack([top // (V * V), (top // V) % V, top % V], 1)
rng = np.random.default_rng(0)
freq = np.bincount(tr, minlength=V).astype(float); pf = freq / freq.sum()
rand = rng.choice(V, size=(3000, 3), p=pf)          # same unigram frequencies, random order
log("real trigram examples", real[:3].tolist())
Rr = fetch(rows_for(real)); Rx = fetch(rows_for(rand))
nr = np.linalg.norm(Rr, axis=-1); nx = np.linalg.norm(Rx, axis=-1)
res = {}
for j in range(H):
    res[j] = (float(np.median(nr[:, j])), float(np.median(nx[:, j])))
log("median row norm per head, real vs random-order n-grams:", {j: (round(a, 3), round(b, 3)) for j, (a, b) in res.items()})
# baseline: rows at random positions in each head
rr = np.stack([offs + rng.integers(0, hv) for _ in range(3000)])
nb = np.linalg.norm(fetch(rr), axis=-1)
log("median norm at uniformly random rows:", [round(float(x), 3) for x in np.median(nb, 0)])
json.dump({"real": [res[j][0] for j in range(H)], "random_order": [res[j][1] for j in range(H)],
           "uniform_rows": [float(x) for x in np.median(nb, 0)]}, open("cache/engram_hash_test.json", "w"))
log("done")
