"""How flat can each attention be? Queries and keys are RMS-normalised over the whole layer and then scaled by the
q_norm / k_norm gains, so a head's logits are bounded by about |g_q,h| |g_k,h| / sqrt(d) (typical-case bound, taking
the normalised vector's energy as spread evenly over heads). If that bound B is small, the softmax is nearly uniform
(weights within a factor exp(2B) of each other) and the attention is just an average of the values: cheap.
Weights only (the norm gain vectors)."""
import sys, os, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from common import Reader, TX, D, P
r = Reader(TX); res = {}
for a, H in [("attn1", 32), ("attn2", 32), ("audio_attn1", 32), ("audio_attn2", 32), ("audio_to_video_attn", 32), ("video_to_audio_attn", 32)]:
    rows = []
    for b in range(48):
        gq = r.t(P + f"transformer_blocks.{b}.{a}.q_norm.weight").reshape(H, -1); gk = r.t(P + f"transformer_blocks.{b}.{a}.k_norm.weight").reshape(H, -1)
        d = gq.shape[1]; B = (gq.norm(dim=1) * gk.norm(dim=1) / d ** 0.5)      # |g_q,h||g_k,h|/sqrt(d), with |u_h| ~ sqrt(d)
        rows.append([float(B.median()), float(B.max())])
    res[a] = rows
    print(a, "median head bound by block (every 4th):", [round(x[0], 2) for x in rows[::4]], flush=True)
for c, rows in res.items():
    flat = [b for b, (m, mx) in enumerate(rows) if mx < 0.35]
    print(c, "blocks where every head is within a factor 2 of uniform (max bound < 0.35):", flat)
json.dump(res, open(f"{D}/tx_flat.json", "w"), indent=1)
