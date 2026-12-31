"""LTX-2 decoder upsamplers, read in the context of the map: each conv writes 8 sub-voxels
(2 time steps x 2 rows x 2 columns) for every output channel, as channel index
((c*2 + t)*2 + y)*2 + x. Split each channel's 8 weight blocks into: the part shared by all 8
(plain replication = smooth upsampling), the time difference (second minus first time step =
motion made by the decoder), the row and column differences (spatial detail), and the rest."""
import json, numpy as np
from safetensors import safe_open

P = "/media/trevor/ac1a2184-6372-4fc3-914c-df1aa95655bd/trevor/models/LTX-2/vae/diffusion_pytorch_model.safetensors"
f = safe_open(P, "pt")
res = {}
for b in range(3):
    W = f.get_tensor(f"decoder.up_blocks.{b}.upsamplers.0.conv.conv.weight").float().numpy()   # (C*8, Cin, 3,3,3)
    C = W.shape[0] // 8
    W = W.reshape(C, 2, 2, 2, -1).astype(np.float64)                                      # c, t, y, x, rest
    tot = (W ** 2).sum()
    mean = W.mean((1, 2, 3), keepdims=True)
    parts = {"shared_by_all_8": (mean ** 2).sum() * 8 / tot}
    for name, ax in (("time_difference", 1), ("row_difference", 2), ("column_difference", 3)):
        d = W.mean(tuple(a for a in (1, 2, 3) if a != ax), keepdims=True)                   # average over the other two axes
        diff = np.take(d, 1, axis=ax) - np.take(d, 0, axis=ax)
        parts[name] = (diff ** 2).sum() * 2 / tot                                           # energy of the +-diff/2 pattern over 8 cells
    parts["interactions_rest"] = 1 - sum(parts.values())
    # cosine between the two time halves, per output channel
    t0 = W[:, 0].reshape(C, -1); t1 = W[:, 1].reshape(C, -1)
    cos = (t0 * t1).sum(1) / (np.linalg.norm(t0, axis=1) * np.linalg.norm(t1, axis=1) + 1e-12)
    res[f"up{b}"] = {"out_channels": C, **{k: round(float(v), 3) for k, v in parts.items()},
                     "time_halves_cosine_quartiles": np.round(np.percentile(cos, [10, 50, 90]), 3).tolist()}
    print(f"up{b}", json.dumps(res[f"up{b}"]), flush=True)
    del W
json.dump(res, open("/home/trevor/Projects/Research/nonneural-visual/video/ltx_upsamplers.json", "w"), indent=1)
