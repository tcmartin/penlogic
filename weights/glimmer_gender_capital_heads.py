"""Find Glimmer heads that apply gender (male -> female, female -> male) and country -> capital, from weights.

For every head in layers 35-51, the OV circuit (token embedding -> value -> output -> post-norm -> unembedding)
is read on a token set made of the relation words plus 1,500 frequent distractor tokens. A head's score for a
relation is hit@1 / hit@5 of the right target among the set (source excluded), on even-numbered pairs (pick)
and odd-numbered pairs (check). Writes results/glimmer_gender_capital_heads.json and, for the best heads, tables
data/head_<relation>.json (source -> top-5 targets with z-scores).
"""
import sys, os, json, time
import numpy as np
sys.path.insert(0, "/home/trevor/Projects/Research/nonneural-lm/mechanisms-deep")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import tensor, shared_subset, GLIM, rms
from icl import wordsets as WS

t0 = time.time()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NH, NKV, DH = 32, 2, 128
gv = json.load(open("/home/trevor/Projects/Research/nonneural-lm/mechanisms-deep/cache/vocab_glimmer.json"))
gidx = {s: i for i, s in enumerate(gv)}
q, g, strs = shared_subset(12000)
words = {}
for w in strs[:1500]:
    words[w] = None
REL = {"female": dict(WS.GENDER), "male": {b: a for a, b in WS.GENDER.items()}, "capital": dict(WS.CAPITAL),
       "country_of": {b: a for a, b in WS.CAPITAL.items()}}
toks = []
for d in REL.values():
    for a, b in d.items():
        for w in (a, b):
            if "Ġ" + w in gidx and " " + w not in words:
                words[" " + w] = None
toks = [w for w in words if ("Ġ" + w[1:] if w.startswith(" ") else w) in gidx]
ids = np.array([gidx["Ġ" + w[1:] if w.startswith(" ") else w] for w in toks])
tix = {w: i for i, w in enumerate(toks)}
pairs = {r: [(tix[" " + a], tix[" " + b]) for a, b in d.items() if " " + a in tix and " " + b in tix] for r, d in REL.items()}
print({r: len(p) for r, p in pairs.items()}, len(toks), flush=True)
o = np.argsort(ids)
E = tensor(GLIM, "token_embd.weight", rows=ids[o])[np.argsort(o)]
U = tensor(GLIM, "output.weight", rows=ids[o])[np.argsort(o)] * tensor(GLIM, "output_norm.weight")
E = rms(E); E -= E.mean(0); U -= U.mean(0)
res = []
for L in range(35, 52):
    an = tensor(GLIM, f"blk.{L}.attn_norm.weight"); Wv = tensor(GLIM, f"blk.{L}.attn_v.weight"); Wo = tensor(GLIM, f"blk.{L}.attn_output.weight")
    post = tensor(GLIM, f"blk.{L}.post_attention_norm.weight")
    Ev = (E * an) @ Wv.T
    B = (U * post) @ Wo
    for h in range(NH):
        kv = h // (NH // NKV)
        M = Ev[:, kv * DH:(kv + 1) * DH] @ B[:, h * DH:(h + 1) * DH].T  # (src, dst)
        rec = {"layer": L, "head": h}
        for r, P in pairs.items():
            src = np.array([a for a, _ in P]); dst = np.array([b for _, b in P])
            S = M[src].copy(); S[np.arange(len(src)), src] = -1e9
            rank = (S > S[np.arange(len(src)), dst][:, None]).sum(1)
            rec[r + "_even"] = float((rank[::2] < 1).mean()); rec[r + "_odd"] = float((rank[1::2] < 1).mean())
            rec[r + "_top5_odd"] = float((rank[1::2] < 5).mean())
        res.append(rec)
    print(f"[{time.time() - t0:.0f}s] L{L}", {r: max(x[r + "_even"] for x in res if x["layer"] == L) for r in pairs}, flush=True)
out = {"heads": res, "best": {}}
for r in pairs:
    b = max(res, key=lambda x: x[r + "_even"])
    out["best"][r] = {"head": f"L{b['layer']}H{b['head']}", "pick_hit1": b[r + "_even"], "check_hit1": b[r + "_odd"], "check_top5": b[r + "_top5_odd"]}
json.dump(out, open(os.path.join(ROOT, "results", "glimmer_gender_capital_heads.json"), "w"), indent=1)
print(json.dumps(out["best"], indent=1))
# tables for the best heads over all tokens in the set
for r, bb in out["best"].items():
    L, h = int(bb["head"][1:].split("H")[0]), int(bb["head"].split("H")[1])
    an = tensor(GLIM, f"blk.{L}.attn_norm.weight"); Wv = tensor(GLIM, f"blk.{L}.attn_v.weight"); Wo = tensor(GLIM, f"blk.{L}.attn_output.weight")
    post = tensor(GLIM, f"blk.{L}.post_attention_norm.weight")
    kv = h // (NH // NKV)
    M = ((E * an) @ Wv[kv * DH:(kv + 1) * DH].T) @ (((U * post) @ Wo[:, h * DH:(h + 1) * DH]).T)
    Z = (M - M.mean(1, keepdims=True)) / (M.std(1, keepdims=True) + 1e-9)
    tab = {}
    for i, w in enumerate(toks):
        if not w.startswith(" "):
            continue
        top = np.argsort(-Z[i])[:6]
        tab[w[1:]] = [(toks[j].strip(), round(float(Z[i, j]), 2)) for j in top if j != i][:5]
    json.dump({"head": bb["head"], "table": tab}, open(os.path.join(ROOT, "data", f"head_{r}.json"), "w"))
print("done", time.time() - t0)
