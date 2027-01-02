"""Step 4 of the Glimmer ICL circuit reading: do the early induction heads hand the copied token on to the late
copy heads? V-composition, read from the weights (nothing runs).

For an induction head I (early) and a late head C, the token attended by I is written into the residual as
post_I(OV_I e_t); C's value matrix reads it and C's output goes to the unembedding. The chain copies if
    S[t, t'] = u_t' . post_C(OV_C(post_I(OV_I e_t)))
is diagonal-dominant (t' = t). Controls: C applied to the raw token (C's own copy score) and I's write sent
straight to the unembedding (I's direct copy score).
"""
import sys, os, json
import numpy as np
sys.path.insert(0, "/home/trevor/Projects/Research/nonneural-lm/mechanisms-deep")
from common import tensor, shared_subset, GLIM, rms

NH, NKV, DH = 32, 2, 128
rng = np.random.default_rng(1)
q, g, strs = shared_subset(12000)
pick = np.sort(rng.choice(3000, 400, replace=False))
gid = g[pick]
o = np.argsort(gid)
E = tensor(GLIM, "token_embd.weight", rows=gid[o])[np.argsort(o)]
U = tensor(GLIM, "output.weight", rows=gid[o])[np.argsort(o)] * tensor(GLIM, "output_norm.weight")
U -= U.mean(0)
En = rms(E)


def ov(L, h, X):
    an = tensor(GLIM, f"blk.{L}.attn_norm.weight"); Wv = tensor(GLIM, f"blk.{L}.attn_v.weight"); Wo = tensor(GLIM, f"blk.{L}.attn_output.weight")
    post = tensor(GLIM, f"blk.{L}.post_attention_norm.weight")
    kv = h // (NH // NKV)
    V = (rms(X) * an) @ Wv[kv * DH:(kv + 1) * DH].T
    return rms(V @ Wo[:, h * DH:(h + 1) * DH].T) * post


def diag_z(S):
    d = np.diag(S)
    return float(((d - S.mean(1)) / (S.std(1) + 1e-9)).mean()), float(((S > d[:, None]).sum(1) == 0).mean())


IND = [(2, 17), (7, 10), (7, 12), (7, 5), (15, 13), (5, 4)]
LATE = [(43, 14), (50, 11), (44, 3), (47, 4), (51, 21)]
res = {"direct_induction": {}, "direct_late": {}, "chain": {}}
late_w = {}
for C in LATE:
    late_w[C] = None
for I in IND:
    WI = ov(*I, En)
    res["direct_induction"][f"L{I[0]}H{I[1]}"] = diag_z(WI @ U.T)
    # does I's write keep token identity at all? compare with the embedding of the same token
    res.setdefault("identity_in_embedding", {})[f"L{I[0]}H{I[1]}"] = diag_z(rms(WI) @ En.T)
    for C in LATE:
        WC = ov(*C, WI + En * 0)  # C reads I's write (the token's own residual at the reading position is different)
        res["chain"][f"L{I[0]}H{I[1]} -> L{C[0]}H{C[1]}"] = diag_z(WC @ U.T)
    print(I, res["direct_induction"][f"L{I[0]}H{I[1]}"], res["identity_in_embedding"][f"L{I[0]}H{I[1]}"], flush=True)
for C in LATE:
    res["direct_late"][f"L{C[0]}H{C[1]}"] = diag_z(ov(*C, En) @ U.T)
# a control chain: random early heads (same layers) instead of the induction heads
ctrl = []
for L in (2, 7, 15):
    for h in rng.choice([x for x in range(NH) if (L, x) not in IND], 3, replace=False):
        WI = ov(L, int(h), En)
        ctrl.append(diag_z(ov(43, 14, WI) @ U.T)[0])
res["control_chain_to_L43H14_z"] = ctrl
print(json.dumps(res, indent=1))
json.dump(res, open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "glimmer_vcomp.json"), "w"), indent=1)
