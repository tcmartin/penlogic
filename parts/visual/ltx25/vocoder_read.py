"""First look at the LTX-2.5 vocoder (weights only): its input conv reads 128 channels (2 stereo x 64 mel bands) over
7 frames. Which bands and which side does it weight, how smooth in time, and how low-rank is it?"""
import sys, os, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from common import Reader, AVAE, D
r = Reader(AVAE); res = {}
for name in ["vocoder.vocoder.conv_pre.weight", "vocoder.bwe_generator.conv_pre.weight"]:
    W = r.get(name).astype(np.float64)              # (out, in, k)
    o, i, k = W.shape; e_in = (W ** 2).sum((0, 2)); e_t = (W ** 2).sum((0, 1))
    s = np.linalg.svd(W.reshape(o, -1), compute_uv=False) ** 2; s /= s.sum()
    # time shape: share of each kernel that is its mean over taps (smoothing) vs differences
    mean_share = float((W.mean(2, keepdims=True) ** 2 * k).sum() / (W ** 2).sum())
    rec = dict(shape=[o, i, k], energy_by_tap=np.round(e_t / e_t.sum(), 3).tolist(), kernel_mean_share=round(mean_share, 3),
               top1=round(float(s[0]), 3), top8=round(float(s[:8].sum()), 3), rank90=int(np.searchsorted(np.cumsum(s), 0.9) + 1))
    if i == 128:
        L, R = e_in[:64], e_in[64:]
        rec["left_vs_right_energy"] = [round(float(L.sum() / e_in.sum()), 3), round(float(R.sum() / e_in.sum()), 3)]
        Wl, Wr = W[:, :64].reshape(o, -1), W[:, 64:].reshape(o, -1)
        rec["left_right_kernel_cosine_median"] = round(float(np.median((Wl * Wr).sum(1) / np.linalg.norm(Wl, axis=1) / np.linalg.norm(Wr, axis=1))), 3)
        band = (L + R); rec["band_energy_deciles"] = np.round([band[j:j + 7].sum() / band.sum() for j in range(0, 64, 7)], 3).tolist()
    res[name] = rec; print(name, json.dumps(rec), flush=True)
json.dump(res, open(f"{D}/vocoder_read.json", "w"), indent=1)
