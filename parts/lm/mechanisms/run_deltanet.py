"""Measurement 5: what memory length do the Gated DeltaNet (linear-attention) layers imply?

Per layer and head, on natural text (16 windows):
  decay per token  alpha_t = exp(g_t),  g_t = -exp(A_log) * softplus(a_t + dt_bias)
  write strength   beta_t = sigmoid(b_t)
  half-life of the decay alone = ln 0.5 / g_t  (tokens until an un-overwritten memory halves)
Conv1d (4 taps, depthwise, before SiLU): relative magnitude of each tap, split by q / k / v channels.
"""
import json, numpy as np, torch
import torch.nn.functional as F
from common import *

ids = base_windows()[:16]
m = load_model()
LY = layers(m)
lin = [i for i in range(len(LY)) if i not in FULL_LAYERS]
store = {}

def hook(li):
    def f(mod, args, kwargs):
        h = args[0] if args else kwargs["hidden_states"]
        a = mod.in_proj_a(h).float(); b = mod.in_proj_b(h).float()
        g = -mod.A_log.float().exp() * F.softplus(a + mod.dt_bias.float())
        store.setdefault(li, {"g": [], "beta": []})
        store[li]["g"].append(g.reshape(-1, g.shape[-1]).cpu()); store[li]["beta"].append(b.sigmoid().reshape(-1, b.shape[-1]).cpu())
    return f

hs = [LY[li].linear_attn.register_forward_pre_hook(hook(li), with_kwargs=True) for li in lin]
with torch.no_grad():
    for i in range(0, 16, 4):
        m.model(input_ids=torch.as_tensor(ids[i:i + 4], device="cuda"))
for h in hs: h.remove()

out = {"layers": {}}
qs = [0.1, 0.5, 0.9]
for li in lin:
    g = torch.cat(store[li]["g"]); beta = torch.cat(store[li]["beta"])
    hl = (np.log(0.5) / g.clamp(max=-1e-6)).numpy()        # tokens
    alpha = g.exp().numpy()
    mod = LY[li].linear_attn
    w = mod.conv1d.weight.float().detach().cpu()[:, 0, :]    # (C, 4); tap 3 = current token
    kd, vd = mod.key_dim, mod.value_dim
    def taps(x):
        a = x.abs().mean(0); return (a / a.sum()).tolist()
    out["layers"][li] = {
        "A": mod.A_log.float().exp().tolist(), "dt_bias": mod.dt_bias.float().tolist(),
        "halflife_median_per_head": np.median(hl, 0).tolist(),
        "halflife_q10_per_head": np.quantile(hl, 0.1, 0).tolist(),
        "halflife_q90_per_head": np.quantile(hl, 0.9, 0).tolist(),
        "alpha_mean_per_head": alpha.mean(0).tolist(),
        "beta_mean_per_head": beta.mean(0).tolist(),
        "frac_tokens_halflife_gt_100": (hl > 100).mean(0).tolist(),
        "frac_tokens_halflife_lt_2": (hl < 2).mean(0).tolist(),
        "conv_tap_share_q": taps(w[:kd]), "conv_tap_share_k": taps(w[kd:2 * kd]), "conv_tap_share_v": taps(w[2 * kd:]),
    }
    L_ = out["layers"][li]
    print(li, "halflife med per head", np.round(L_["halflife_median_per_head"], 1).tolist(),
          "beta", np.round(np.mean(L_["beta_mean_per_head"]), 2),
          "taps k", np.round(L_["conv_tap_share_k"], 2).tolist(), flush=True)
json.dump(out, open(OUT + "/deltanet.json", "w"), indent=1)
