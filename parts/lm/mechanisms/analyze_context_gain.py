"""Where does the gain from 256 -> 1024 tokens of context come from? Split the context-curve targets by
whether the target token (or the bigram/trigram ending in it) appears in the far context (256..1024 tokens
back) but not in the near context (last 256 tokens)."""
import json, numpy as np
from common import OUT, windows
W = windows(); T = W.shape[1]
cc = np.load(OUT + "/context_curve.npz"); tpos = cc["tpos"]
g = {c: cc[f"lp_c{c}"].reshape(len(W), len(tpos)) for c in [64, 256, 1024]}
rows = []
cat = np.empty((len(W), len(tpos)), dtype=object)
for n in range(len(W)):
    s = W[n]
    for i, p in enumerate(tpos):
        near = s[p - 256:p]; far = s[p - 1024:p - 256]
        t = s[p]
        def has_ngram(ctx, k):   # does (s[p-k+1..p-1], t) occur inside ctx?
            pat = np.append(s[p - k + 1:p], t)
            if len(ctx) < k: return False
            win = np.lib.stride_tricks.sliding_window_view(ctx, k)
            return bool((win == pat).all(1).any())
        if has_ngram(near, 3): c = "trigram_in_near"
        elif has_ngram(far, 3): c = "trigram_only_in_far"
        elif t in near: c = "token_in_near"
        elif t in far: c = "token_only_in_far"
        else: c = "token_unseen"
        cat[n, i] = c
out = {}
for c in ["trigram_in_near", "trigram_only_in_far", "token_in_near", "token_only_in_far", "token_unseen"]:
    mk = cat == c
    out[c] = {"frac": float(mk.mean()), "loss_c64": float(-g[64][mk].mean()), "loss_c256": float(-g[256][mk].mean()),
              "loss_c1024": float(-g[1024][mk].mean()),
              "gain_256_to_1024": float((g[1024][mk] - g[256][mk]).mean()),
              "share_of_total_gain": float((g[1024][mk] - g[256][mk]).sum() / (g[1024] - g[256]).sum())}
    print(c, out[c])
json.dump(out, open(OUT + "/context_gain.json", "w"), indent=1)
