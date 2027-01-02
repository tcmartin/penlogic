"""Glimmer's relation heads, checked on held-out pairs, and turned into token -> token maps.

ov_heads.py found heads in layers 35-51 whose OV circuit maps a token to a related token (country ->
capital, month -> next month, word -> plural, ...). Those scores used all pairs of each relation both to
pick the head and to score it. Here, for every head in layers 35-51, we recompute per-pair ranks, pick
the best head on the even-numbered pairs and report its accuracy on the odd-numbered pairs only.

Then, for the head chosen on all pairs, we write a map over the 12,000-token subset: for each source
token, the top 5 targets and their row z-scores, keeping only rows whose best target stands out
(z >= 5). These are the "mapping-head tables".
Outputs: cache/relation_heads_heldout.json, tables/glimmer_head_<relation>.npz (+ .sample.txt)
"""
import json, time
import numpy as np
from common import *
import relations

t0 = time.time()
def log(*a): print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
q, g, strs = shared_subset(12000)
n = len(q); idx = {s: i for i, s in enumerate(strs)}
rels = relations.build(strs)
order = np.argsort(g); inv = np.argsort(order)
E = tensor(GLIM, "token_embd.weight", rows=g[order])[inv]
U = tensor(GLIM, "output.weight", rows=g[order])[inv] * tensor(GLIM, "output_norm.weight")
E = rms(E); E -= E.mean(0); U -= U.mean(0)
LAYERS = list(range(35, 52))
hits = {}            # (L, h) -> {rel: array of ranks}
keepAB = {}
for L in LAYERS:
    an = tensor(GLIM, f"blk.{L}.attn_norm.weight"); post = tensor(GLIM, f"blk.{L}.post_attention_norm.weight")
    Wv = tensor(GLIM, f"blk.{L}.attn_v.weight"); Wo = tensor(GLIM, f"blk.{L}.attn_output.weight")
    Ev = (E * an) @ Wv.T; Ball = (U * post) @ Wo
    for h in range(32):
        kv = h // 16
        A = Ev[:, kv * 128:(kv + 1) * 128]; B = Ball[:, h * 128:(h + 1) * 128]
        r = {}
        for name, pairs in rels.items():
            src = np.array([idx[a] for a, b in pairs]); tgt = np.array([idx[b] for a, b in pairs])
            R = A[src] @ B.T
            tv = R[np.arange(len(src)), tgt]
            r[name] = (R > tv[:, None]).sum(1)
        hits[(L, h)] = r
        keepAB[(L, h)] = (A.astype(np.float16), B.astype(np.float16))
    log("layer", L)
res = {}
for name, pairs in rels.items():
    even = np.arange(len(pairs)) % 2 == 0
    best = max(hits, key=lambda k: (hits[k][name][even] < 10).mean() + 1e-3 * (1.0 / (1 + hits[k][name][even])).mean())
    rk = hits[best][name]
    best_all = max(hits, key=lambda k: (hits[k][name] < 10).mean())
    res[name] = {"head_chosen_on_even": f"L{best[0]}H{best[1]}", "odd_pairs": int((~even).sum()),
                 "odd_hit@1": float((rk[~even] < 1).mean()), "odd_hit@10": float((rk[~even] < 10).mean()),
                 "head_chosen_on_all": f"L{best_all[0]}H{best_all[1]}", "all_hit@10": float((hits[best_all][name] < 10).mean())}
    log(name, res[name])
json.dump(res, open("cache/relation_heads_heldout.json", "w"), indent=1)

# mapping tables from the heads chosen on all pairs (one table per distinct head)
done = {}
for name, v in res.items():
    hname = v["head_chosen_on_all"]
    if hname in done:
        continue
    L, h = map(int, hname[1:].split("H"))
    A, B = keepAB[(L, h)]
    S = A.astype(np.float32) @ B.astype(np.float32).T                      # (n, n)
    S = (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-9)
    ti, tz = topk_rows(S, 5)
    ok = tz[:, 0] >= 5
    src = np.repeat(q[ok], 5).astype(np.int32); dst = q[ti[ok]].ravel().astype(np.int32)
    w = np.exp(tz[ok] - tz[ok][:, :1]); w /= w.sum(1, keepdims=True)
    fn = f"tables/glimmer_head_{hname}.npz"
    np.savez_compressed(fn, src=src, dst=dst, w=w.ravel().astype(np.float16), z=tz[ok].ravel().astype(np.float16))
    rel_names = [k for k, vv in res.items() if vv["head_chosen_on_all"] == hname]
    with open(fn.replace(".npz", ".sample.txt"), "w") as f:
        f.write(f"# Glimmer head {hname}, best head for {rel_names}; rows kept: {int(ok.sum())} of {n}\n")
        for s in [" France", " Japan", " Paris", " January", " Monday", " three", " first", " good", " king", " river",
                  " walk", " run", " city", " dog", " big", " 1", "5", " north", " he", " war"]:
            if s in idx:
                i = idx[s]
                f.write(repr(s) + " -> " + ", ".join(f"{strs[j]!r}:{z:.1f}" for j, z in zip(ti[i], tz[i])) + "\n")
    done[hname] = (int(ok.sum()), os.path.getsize(fn))
    log("table", hname, rel_names, "rows", int(ok.sum()), "bytes", os.path.getsize(fn))
json.dump({"heldout": res, "tables": done}, open("cache/relation_heads_heldout.json", "w"), indent=1)
log("done")
