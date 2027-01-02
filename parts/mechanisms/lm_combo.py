"""All smoothing components together in one mixture (same protocol as lm_final.py)."""
import numpy as np, json
exec(open("lm_final.py").read().split("cands = []")[0])
names = ["engram", "embed", "q08_embed", "glimmer_embed", "glimmer_out", "glimmer_pred"]
for combo in [["glimmer_pred"], ["glimmer_pred", "embed"], ["glimmer_pred", "embed", "engram"], names]:
    ps = [np.load(f"cache/comp_{n}_smooth.npz")["p"] for n in combo]
    P = np.concatenate([base] + [p[:, None] for p in ps], 1)
    bk = ctxb
    Wb = em(base[tune], bk[tune]); bb = bpb(base, bk, Wb, held)
    Wt = em(P[tune], bk[tune]); bt = bpb(P, bk, Wt, held)
    print(f"{'+'.join(combo)}: {bt:.4f} bpb (change {bt-bb:+.4f} vs {bb:.4f})", flush=True)
