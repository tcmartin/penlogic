"""The LTX-2 decoder's middle block: each ResNet's first convolution is nearly rank one
(one direction holds 77-87% of its energy). Read that direction: which input channels and which
of the 3x3x3 taps it reads, and how the output pattern is spread over channels."""
import json, numpy as np
from safetensors import safe_open
f = safe_open("/media/trevor/ac1a2184-6372-4fc3-914c-df1aa95655bd/trevor/models/LTX-2/vae/diffusion_pytorch_model.safetensors", "pt")
res = {}
for r in range(5):
    W = f.get_tensor(f"decoder.mid_block.resnets.{r}.conv1.conv.weight").float().numpy().reshape(1024, -1)
    v = np.random.default_rng(0).standard_normal(W.shape[1])
    for _ in range(30):
        u = W @ v; u /= np.linalg.norm(u); v = W.T @ u; s = np.linalg.norm(v); v /= s
    share = s ** 2 / (W ** 2).sum()
    V = v.reshape(1024, 3, 3, 3)
    taps_t = (V ** 2).sum((0, 2, 3)); taps_sp = (V ** 2).sum((0, 1))
    ch = (V ** 2).sum((1, 2, 3)); chs = np.sort(ch)[::-1]
    same_sign = abs(V.sum((1, 2, 3))).sum() / np.abs(V).sum()
    res[f"resnet{r}"] = {"top_share": round(float(share), 3),
                         "input_time_taps": np.round(taps_t, 3).tolist(),
                         "input_centre_tap_share_spatial": round(float(taps_sp[1, 1]), 3),
                         "input_channels_for_90pct": int(np.searchsorted(np.cumsum(chs), 0.9) + 1),
                         "output_channels_for_90pct": int(np.searchsorted(np.cumsum(np.sort(u ** 2)[::-1]), 0.9) + 1),
                         "kernel_mostly_one_sign_share": round(float(same_sign), 3)}
    print(r, json.dumps(res[f"resnet{r}"]), flush=True)
json.dump(res, open("ltx_midblock.json", "w"), indent=1)
