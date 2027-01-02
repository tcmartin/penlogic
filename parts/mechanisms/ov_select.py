"""Read the Glimmer attention heads that the system map says are anchored to tokens at both ends.

The map (MAP-muse-glimmer-1.5-30b.md) shows that the value matrices of the late global layers read the
token-embedding directions at 3-4x chance, and their output matrices write into the output head's main
directions at 1.2-1.8x chance. Those heads take a source token and vote for output tokens, so their OV
circuit through raw embedding -> output head is the right reading, not an approximation of something else.
Early layers 0-4 also read tokens, but write at chance into output directions (they feed later layers).

This script: (1) prints per-layer summaries of copy and relation scores from cache/ov_glimmer_stats.json;
(2) builds tables from the selected late heads: one "copy-family" table (diagonal removed: what a head
votes for besides the token itself) and per-head relation examples.
Output: tables/glimmer_late_ov.npz, cache/ov_glimmer_select.json
"""
import json, sys, time
import numpy as np
from common import *
import relations

t0 = time.time()
def log(*a): print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
st = json.load(open("cache/ov_glimmer_stats.json"))
H = st["heads"]; rels = list(st["relations"])
LATE = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "43,44,47,49,50,51").split(",")]
summary = {}
for L in sorted(set(h["layer"] for h in H)):
    hs = [h for h in H if h["layer"] == L]
    summary[L] = {"best_copy_z": max(h["copy_z_mean"] for h in hs), "most_negative_copy_z": min(h["copy_z_mean"] for h in hs),
                  "best_relation": max(((r, max(h[r] for h in hs)) for r in rels), key=lambda t: t[1])}
for L, v in summary.items():
    log(f"L{L}", v)
# specific relation heads: high on a semantic relation, low on morphology/copy
spec = []
for h in H:
    sem = max(h.get(r, 0) for r in ("country_capital", "capital_country", "country_adj", "adj_country", "antonym", "month_next", "day_next", "numword_next", "ordinal_next"))
    morph = np.mean([h.get(r, 0) for r in ("plural", "capitalize", "nospace")])
    spec.append((sem - morph, h["layer"], h["head"], sem, morph))
spec.sort(reverse=True)
log("most relation-specific heads (semantic hit@10 minus morphology hit@10):", spec[:12])

q, g, strs = shared_subset(12000)
order = np.argsort(g); inv = np.argsort(order)
E = tensor(GLIM, "token_embd.weight", rows=g[order])[inv]
U = tensor(GLIM, "output.weight", rows=g[order])[inv] * tensor(GLIM, "output_norm.weight")
E = rms(E); E -= E.mean(0); U -= U.mean(0)
M = np.zeros((len(q), len(q)), np.float32)
idx = {s: i for i, s in enumerate(strs)}
examples = {}
for L in LATE:
    an = tensor(GLIM, f"blk.{L}.attn_norm.weight"); post = tensor(GLIM, f"blk.{L}.post_attention_norm.weight")
    Wv = tensor(GLIM, f"blk.{L}.attn_v.weight"); Wo = tensor(GLIM, f"blk.{L}.attn_output.weight")
    Ev = (E * an) @ Wv.T; B = (U * post) @ Wo
    for kv in range(2):
        Bg = B[:, kv * 16 * 128:(kv + 1) * 16 * 128].reshape(len(q), 16, 128).sum(1)
        Mk = Ev[:, kv * 128:(kv + 1) * 128] @ Bg.T
        M += (Mk - Mk.mean(1, keepdims=True)) / (Mk.std(1, keepdims=True) + 1e-9)
    for w in [" France", " king", " January", " (", " river", " three", " Paris", " computer"]:
        i = idx.get(w)
        if i is None: continue
        S = Ev[:, :128][i] @ B[:, :16 * 128].reshape(len(q), 16, 128).sum(1).T
        examples.setdefault(w, {})[L] = [strs[j] for j in np.argsort(-S)[:8]]
    log("layer", L, "added")
np.save("cache/ov_glimmer_late_sum.npy", M.astype(np.float16))
json.dump({"summary": {str(k): v for k, v in summary.items()}, "specific": spec[:30], "examples": examples},
          open("cache/ov_glimmer_select.json", "w"), indent=1, ensure_ascii=False)
log("done")
