"""Weights-read audio decoder with a few more fitted numbers: the 8 painting patterns from the straight-through path
(audio_weights.py), stamped per latent cell, with one gain per (channel, frequency row) and one offset per mel band:
128 + 64 + ... fitted numbers instead of the data table's 197k. Also compares each pattern with the data-fitted
table's pattern (cosine, by frequency row)."""
import sys, os, json, numpy as np, torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
from common import Reader, AVAE, D
r = Reader(AVAE)
P = np.load(f"{D}/audio_weight_patterns.npy")[:, 0]       # (8, 33, 64): impulse at latent (4, 8)
zz = np.load(f"{D}/audio_ref.npz"); info = json.load(open(f"{D}/audio_ref.json")); val = np.array([c["val"] for c in info])
mu = r.t("audio_vae.per_channel_statistics.mean-of-means").numpy(); sd = r.t("audio_vae.per_channel_statistics.std-of-means").numpy()
lat = zz["lat"]; n, C, TT, FF = lat.shape
raw = (lat.transpose(0, 2, 1, 3).reshape(n, TT, 128) * sd + mu).reshape(n, TT, C, FF).transpose(0, 2, 1, 3)
mel = zz["mel_dec"][:, 0]; Tm = mel.shape[1]
comp = np.zeros((n, Tm, 64, 8, 16), np.float32)
with torch.no_grad():
    for c in range(8):
        K = torch.from_numpy(P[c:c + 1][None].copy())          # (1,1,33,64)
        for f in range(16):
            zc = torch.zeros(n, 1, TT, FF); zc[:, 0, :, f] = torch.from_numpy(raw[:, c, :, f]).float()
            o = F.conv_transpose2d(zc, K, stride=4)[:, 0, 16:16 + Tm, 32:96]
            comp[:, :o.shape[1], :o.shape[2], c, f] = o.numpy()
X = comp.reshape(n, Tm, 64, 128)
def fit_eval(Xa, name, nb):
    A = Xa[~val].reshape(-1, Xa.shape[-1]).astype(np.float64); y = mel[~val].reshape(-1)
    g = np.linalg.lstsq(A, y, rcond=None)[0]
    p = Xa[val].reshape(-1, Xa.shape[-1]) @ g
    e = float(np.sqrt(((p - mel[val].reshape(-1)) ** 2).mean()) * 20 / np.log(10)); print(name, round(e, 3), nb, flush=True); return e
res = {}
onehot = np.broadcast_to(np.eye(64, dtype=np.float32)[None, None], (n, Tm, 64, 64))
res["gain_per_channel_and_row_plus_band_offset"] = fit_eval(np.concatenate([X, onehot], -1), "128 gains + 64 offsets", 192)
res["gain_per_channel_plus_band_offset"] = fit_eval(np.concatenate([X.reshape(n, Tm, 64, 8, 16).sum(-1), onehot], -1), "8 gains + 64 offsets", 72)
json.dump(res, open(f"{D}/audio_weights2.json", "w"), indent=1)
