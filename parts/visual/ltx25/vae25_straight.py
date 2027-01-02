"""Weights-only video decoder for LTX-2.5: the decoder's straight-through path alone (conv_in -> identity ResNet
shortcuts -> the four depth-to-space convs -> conv_out), with every ResNet side branch dropped and pixel norm/SiLU at
the output replaced by a gain. No data is used to build it; 6 numbers (a gain and offset per colour) are then fitted
on training clips. Scored against the real 2.5 decoder on held-out clips."""
import sys, os, json, numpy as np, torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
from common import Reader, VVAE, D
from video_motion import psnr, tou8
r = Reader(VVAE); torch.set_num_threads(2)
def conv(x, k):
    w = r.t(k + ".conv.weight"); b = r.t(k + ".conv.bias")
    x = torch.cat([x[:, :, :1], x, x[:, :, -1:]], 2)                 # replicate one frame each side (non-causal)
    return F.conv3d(x, w, b, padding=(0, 1, 1))
def d2s(x, st):
    b, c, t, h, w = x.shape; p1, p2, p3 = st; C = c // (p1 * p2 * p3)
    x = x.reshape(b, C, p1, p2, p3, t, h, w).permute(0, 1, 5, 2, 6, 3, 7, 4).reshape(b, C, t * p1, h * p2, w * p3)
    return x[:, :, 1:] if p1 == 2 else x
def straight(z):
    mu = r.t("per_channel_statistics.mean-of-means"); sd = r.t("per_channel_statistics.std-of-means")
    x = z * sd[None, :, None, None, None] + mu[None, :, None, None, None]
    x = conv(x, "decoder.conv_in")
    for k, st in [("decoder.up_blocks.1.conv", (2, 2, 2)), ("decoder.up_blocks.3.conv", (2, 2, 2)), ("decoder.up_blocks.5.conv", (2, 1, 1)), ("decoder.up_blocks.7.conv", (1, 2, 2))]:
        x = d2s(conv(x, k), st)
    x = conv(x, "decoder.conv_out")                                   # (b, 48, T, H/4, W/4)
    b, c, t, h, w = x.shape
    return x.reshape(b, 3, 4, 4, t, h, w).permute(0, 4, 5, 3, 6, 2, 1).reshape(b, t, h * 4, w * 4, 3)   # (c p r q): q is row, r column
if __name__ == "__main__":
    out = {}
    with torch.no_grad():
        for split in ("train", "val"):
            Z = np.load(f"{D}/v25_{split}_lat.npy").astype(np.float32); R = np.load(f"{D}/v25_{split}_rec.npy", mmap_mode="r")
            keep = [i for i in range(len(Z)) if np.asarray(R[i]).any()]
            out[split] = (np.concatenate([straight(torch.from_numpy(Z[i:i + 1])).numpy() for i in keep]), np.asarray(R)[keep])
            print(split, out[split][0].shape, flush=True)
    S, R = out["train"]; A = np.stack([S.reshape(-1, 3), np.ones((S.size // 3, 3))], -1)       # per colour: gain, offset
    y = R.reshape(-1, 3).astype(np.float64) / 127.5 - 1
    g = [np.linalg.lstsq(A[:, c], y[:, c], rcond=None)[0] for c in range(3)]
    Sv, Rv = out["val"]
    P = np.stack([Sv[..., c] * g[c][0] + g[c][1] for c in range(3)], -1)
    res = dict(psnr_vs_real_decoder=psnr(tou8(P), Rv), gains=[[float(a), float(b)] for a, b in g], fitted_numbers=6)
    # with the other channel order guess (r row, q column), in case the unpatchify order is transposed
    json.dump(res, open(f"{D}/vae25_straight.json", "w"), indent=1); print(json.dumps(res))
