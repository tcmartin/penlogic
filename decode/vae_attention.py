"""The one attention layer in the Z-Image VAE decoder (middle block, 512 wide, one head), read from
its weights: does its value-output path copy features (OV eigenvalues), how many directions it
uses, and whether its query-key form is dominated by a few directions (global gating)."""
import json, numpy as np
from safetensors import safe_open
f = safe_open("/srv/ai/models/Z-Image-Turbo/vae/diffusion_pytorch_model.safetensors", "pt")
g = lambda k: f.get_tensor(k).double().numpy()
pre = "decoder.mid_block.attentions.0."
gn = g(pre + "group_norm.weight")
Wq, Wk, Wv, Wo = (g(pre + n + ".weight") for n in ("to_q", "to_k", "to_v", "to_out.0"))
OV = Wo @ (Wv * gn[None]); QK = (Wq * gn[None]).T @ (Wk * gn[None])
ev = np.linalg.eigvals(OV)
def rank(M, q):
    s = np.linalg.svd(M, compute_uv=False) ** 2; return int(np.searchsorted(np.cumsum(s) / s.sum(), q) + 1)
res = {"ov_copy_score": round(float(ev.real.sum() / np.abs(ev).sum()), 3), "ov_rank_50_90": [rank(OV, .5), rank(OV, .9)],
       "qk_rank_50_90": [rank(QK, .5), rank(QK, .9)], "qk_symmetric_share": round(float((((QK + QK.T) / 2) ** 2).sum() / (QK ** 2).sum()), 3),
       "ov_gain_vs_identity_frobenius": round(float(np.linalg.norm(OV) / np.sqrt(len(OV))), 3)}
print(json.dumps(res)); json.dump(res, open("vae_attention.json", "w"), indent=1)
