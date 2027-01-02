"""Combine PenLogic's embedding-offset method with Glimmer's relation heads on PenLogic's relation questions.

Offset method (as in penlogic/weights/relations.py): leave-one-out, offset = mean(b - a) over 8 other
pairs, candidates scored by cosine to a + offset, a excluded. Here on Qwen4's output-head rows over the
12,000-token subset. Head score: the relation head's OV row for " a", z-scored over the subset. Fusion:
sum of the two z-scores (each z-scored over candidates). No weights are fitted.
Output: results_penlogic_combo.json"""
import json
import numpy as np
from common import *
src = open("/home/trevor/Projects/Research/penlogic/weights/relations.py").read()
REL = eval(src.split("REL = ")[1].split("\n}\n")[0] + "\n}")
HEAD = {"capital": (40, 27), "language": (40, 27), "plural": (51, 27), "past": (47, 9), "opposite": (44, 16)}
q, g, strs = shared_subset(12000); idx = {s: i for i, s in enumerate(strs)}
Uq = tensor(QWEN4, "output.weight", rows=np.sort(q))[np.argsort(np.argsort(q))]
Uq -= Uq.mean(0); Uq /= np.linalg.norm(Uq, axis=1, keepdims=True)
o = np.argsort(g); inv = np.argsort(o)
E = rms(tensor(GLIM, "token_embd.weight", rows=g[o])[inv]); E -= E.mean(0)
UG = tensor(GLIM, "output.weight", rows=g[o])[inv] * tensor(GLIM, "output_norm.weight"); UG -= UG.mean(0)
out = {}
for rel, pairs in REL.items():
    L, h = HEAD[rel]
    an = tensor(GLIM, f"blk.{L}.attn_norm.weight"); post = tensor(GLIM, f"blk.{L}.post_attention_norm.weight")
    Wv = tensor(GLIM, f"blk.{L}.attn_v.weight")[(h // 16) * 128:(h // 16 + 1) * 128]
    Wo = tensor(GLIM, f"blk.{L}.attn_output.weight")[:, h * 128:(h + 1) * 128]
    A = (E * an) @ Wv.T; B = (UG * post) @ Wo
    pp = [(a, b) for a, b in pairs if " " + a in idx and " " + b in idx]
    sc = {"offset": 0, "head": 0, "fused": 0, "n": len(pp), "n_all": len(pairs)}
    for i, (a, b) in enumerate(pp):
        seeds = [p for j, p in enumerate(pp) if j != i][:8]
        off = np.mean([Uq[idx[" " + y]] - Uq[idx[" " + x]] for x, y in seeds], 0)
        so = Uq @ (Uq[idx[" " + a]] + off)
        sh = A[idx[" " + a]] @ B.T
        for name, s_ in (("offset", so), ("head", sh), ("fused", (so - so.mean()) / so.std() + (sh - sh.mean()) / sh.std())):
            s_ = s_.copy(); s_[idx[" " + a]] = -np.inf
            sc[name] += int(np.argmax(s_) == idx[" " + b])
    out[rel] = sc; print(rel, sc, flush=True)
json.dump(out, open("results_penlogic_combo.json", "w"), indent=1)
