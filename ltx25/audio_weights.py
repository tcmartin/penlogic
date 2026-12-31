"""LTX-2.5 audio VAE decoder read from its weights (no data, no model run): compose the straight-through path
conv_in -> (ResNet shortcuts: identity or 1x1 nin) -> nearest x2 + conv upsamplers -> conv_out, with the ResNet
side branches dropped (pixel norm has no learned scale, so the branches cannot be linearised the way GroupNorm
branches were). The result is linear: each of the 8 latent channels paints one fixed log-mel pattern, the same at
every frequency row and time step (the decoder is a convolution in both axes; time convs are causal).
Then (a) compare with the data-fitted table, (b) decode with these 8 patterns and 9 fitted numbers (gain per
channel + bias) chosen on training clips, scored on held-out clips against the real decoder."""
import sys, os, json, numpy as np, torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
from common import Reader, AVAE, D
r = Reader(AVAE); pre = "audio_vae.decoder."
def cw(k): return r.t(pre + k + ".conv.weight")
def conv(x, k):
    w = cw(k); kt = w.shape[2]
    if kt == 1: return F.conv2d(x, w)
    x = F.pad(x, (1, 1, 2, 0))            # (freq left, freq right, time before, time after): causal in time
    return F.conv2d(x, w)
def straight(z):
    x = conv(z, "conv_in")
    for lvl in (2, 1, 0):
        for b in range(3):
            k = f"up.{lvl}.block.{b}.nin_shortcut"
            if pre + k + ".conv.weight" in r.keys: x = conv(x, k)
        if lvl > 0:
            x = F.interpolate(x, scale_factor=2.0, mode="nearest")
            x = conv(x, f"up.{lvl}.upsample.conv")[:, :, 1:]                   # then drop the first time step, as the code does
    return conv(x, "conv_out")
with torch.no_grad():
    T, Fq = 9, 16
    z = torch.zeros(8, 8, T, Fq)
    for c in range(8): z[c, c, T // 2, Fq // 2] = 1
    pats = straight(z) - straight(torch.zeros(1, 8, T, Fq))       # remove the bias path
print("pattern tensor", tuple(pats.shape))
res = {}
P = pats.numpy()            # (8 latent ch, 2 out ch, time, freq)
cen_t, cen_f = 4 * (T // 2) - 1, 4 * (Fq // 2)
for c in range(8):
    p = P[c, 0]; e = p ** 2
    tt, ff = np.nonzero(e > 0.01 * e.max())
    res[f"ch{c}"] = dict(norm=float(np.sqrt(e.sum())), time_extent=[int(tt.min() - cen_t), int(tt.max() - cen_t)],
                         freq_extent=[int(ff.min() - cen_f), int(ff.max() - cen_f)],
                         share_in_own_4x4=float(e[cen_t - 3:cen_t + 1, cen_f:cen_f + 4].sum() / e.sum()),
                         stereo_cos=float((P[c, 0] * P[c, 1]).sum() / np.linalg.norm(P[c, 0]) / np.linalg.norm(P[c, 1])))
    print(c, res[f"ch{c}"], flush=True)
np.save(f"{D}/audio_weight_patterns.npy", P)

# encoder straight-through path (identity / 1x1 shortcuts, strided convs, conv_out; branches and norm dropped):
# the reading pattern of latent channel c = gradient of its centre value with respect to the log-mel input
def enc_straight(x):
    e = "audio_vae.encoder."
    def c3(x, k): return F.conv2d(F.pad(x, (1, 1, 2, 0)), r.t(e + k + ".conv.weight"))
    x = c3(x, "conv_in")
    for lvl in range(3):
        for b in range(2):
            k = e + f"down.{lvl}.block.{b}.nin_shortcut.conv.weight"
            if k in r.keys: x = F.conv2d(x, r.t(k))
        if lvl < 2:
            x = F.conv2d(F.pad(x, (0, 1, 2, 0)), r.t(e + f"down.{lvl}.downsample.conv.weight"), stride=2)
    return c3(x, "conv_out")[:, :8]
Tm, Fm = 64, 64
xin = torch.zeros(1, 2, Tm, Fm, requires_grad=True)
zc = enc_straight(xin); ct, cf = zc.shape[2] // 2, zc.shape[3] // 2
cos = []
Pt = torch.from_numpy(P)
for c in range(8):
    g, = torch.autograd.grad(zc[0, c, ct, cf], xin, retain_graph=True)
    g = g[0]
    # painting pattern of channel c placed at the same latent cell: the decoder maps latent (ct, cf) to mel rows
    # 4ct-3..4ct and bins 4cf..4cf+3; the impulse pattern above was centred at latent (T//2, Fq//2) = (4, 8)
    dt0 = 4 * ct - 4 * (T // 2); df0 = 4 * cf - 4 * (Fq // 2)
    paint = torch.zeros_like(g)
    for tt in range(P.shape[2]):
        for ff in range(P.shape[3]):
            a, b = tt + dt0, ff + df0
            if 0 <= a < Tm and 0 <= b < Fm: paint[:, a, b] = Pt[c, :, tt, ff]
    cs = float((g * paint).sum() / (g.norm() * paint.norm() + 1e-12)); cos.append(cs)
    print("channel", c, "encoder reading vs decoder painting cosine", round(cs, 3), flush=True)
res["encoder_reading_vs_decoder_painting_cos"] = cos
# best matching decoder channel for each encoder channel
# decoder from the patterns: mel = sum_c g_c * (z_c painted with pattern c) + b ; latent must be de-normalised first
zz = np.load(f"{D}/audio_ref.npz"); info = json.load(open(f"{D}/audio_ref.json")); val = np.array([c["val"] for c in info])
mu = r.t("audio_vae.per_channel_statistics.mean-of-means").numpy(); sd = r.t("audio_vae.per_channel_statistics.std-of-means").numpy()
lat = zz["lat"]; n, C, TT, FF = lat.shape
raw = lat.transpose(0, 2, 1, 3).reshape(n, TT, 128) * sd + mu                    # patchified order (c, f) -> 128
raw = raw.reshape(n, TT, C, FF).transpose(0, 2, 1, 3)
with torch.no_grad():
    # the straight path is linear and shift-invariant (stride 4 in time and frequency), so decoding = stamping each
    # channel's impulse pattern: a transposed convolution with the pattern as kernel (impulse sat at latent (4, 8))
    zt = torch.from_numpy(raw).float(); per = []
    for c in range(8):
        K = torch.from_numpy(P[c:c + 1, 0:1].copy())                       # (1, 1, 33, 64)
        o = F.conv_transpose2d(zt[:, c:c + 1], K, stride=4)[:, 0]       # out[4t+i, 4f+j] += z K[i, j]
        o = o[:, 16:16 + 4 * TT - 3, 32:32 + 64]
        o = F.pad(o, (0, 64 - o.shape[2], 0, 4 * TT - 3 - o.shape[1]))
        per.append(o.numpy())
per = np.stack(per, -1)          # (n, time, freq, 8)
print('painted', per.shape, flush=True)
mel = zz["mel_dec"][:, 0]; Tm = min(mel.shape[1], per.shape[1]); per = per[:, -Tm:] if False else per[:, :Tm]; mel = mel[:, :Tm]
Xtr = np.concatenate([per[~val].reshape(-1, 8), np.ones((per[~val].size // 8, 1))], 1); ytr = mel[~val].reshape(-1)
g = np.linalg.lstsq(Xtr, ytr, rcond=None)[0]
pred = per[val] @ g[:8] + g[8]
err = float(np.sqrt(((pred - mel[val]) ** 2).mean()) * 20 / np.log(10))
res["weights_decoder"] = dict(gains=[float(x) for x in g], heldout_logmel_err_dB=err, fitted_numbers=9)
# shift check: the decoder's output may be offset in time by the causal padding; try offsets
best = (err, 0)
for s in range(-4, 5):
    if s == 0: continue
    a = per[:, max(0, -s):Tm - max(0, s)]; b = mel[:, max(0, s):Tm - max(0, -s)] if True else None
    Xs = np.concatenate([a[~val].reshape(-1, 8), np.ones((a[~val].size // 8, 1))], 1); gs = np.linalg.lstsq(Xs, b[~val].reshape(-1), rcond=None)[0]
    e = float(np.sqrt(((a[val] @ gs[:8] + gs[8] - b[val]) ** 2).mean()) * 20 / np.log(10)); best = min(best, (e, s))
res["weights_decoder"]["best_time_offset"] = dict(err_dB=best[0], offset=best[1])
print(json.dumps(res["weights_decoder"]), flush=True)
json.dump(res, open(f"{D}/audio_weights.json", "w"), indent=1)
