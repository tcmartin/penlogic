"""Round 2 on video motion. What shape does the change inside each 8-frame block have, and can a code rule make it?
Oracles (from the real decoder's own frames, held-out clips):
  pca_k      : share of within-block change (frame minus block mean) explained by k temporal profiles shared by all pixels
  ramp       : block mean + a per-pixel amplitude times one shared temporal profile (best case for a 'ramp' model)
  crossfade  : block mean + alpha_j x (next block mean - previous block mean), alpha_j fitted on training clips
Code rules (latents only):
  still+crossfade : the still table's block images, cross-faded with alpha_j from the same rule
  still+ramp      : a table that predicts only the per-pixel ramp amplitude (8x fewer outputs than a full block table)
All scored against the real 2.5 decoder: PSNR and motion SNR (share of within-block change reproduced)."""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from video_motion import psnr, motion_snr, blockmean_f, fit, decode, X_of, unY, tou8, F, P, D
t00 = time.time()
Ztr = np.load(f"{D}/v25_train_lat.npy").astype(np.float32); Rtr = np.load(f"{D}/v25_train_rec.npy")
Zva = np.load(f"{D}/v25_val_lat.npy").astype(np.float32); Rva = np.load(f"{D}/v25_val_rec.npy")
k = Rtr.reshape(len(Rtr), -1).any(1); Ztr, Rtr = Ztr[k], Rtr[k]; k = Rva.reshape(len(Rva), -1).any(1); Zva, Rva = Zva[k], Rva[k]
res = {}
def sc(name, out):
    o = tou8(out); res[name] = dict(psnr=round(psnr(o, Rva), 2), motion_snr=round(motion_snr(o, Rva), 2))
    print(name, res[name], f"{time.time()-t00:.0f}s", flush=True); json.dump(res, open(f"{D}/video_motion2.json", "w"), indent=1)
def dev(v):   # within-block change for blocks 1,2: (n, 2, 8, H, W, 3)
    v = v.astype(np.float32) / 127.5 - 1 if v.dtype == np.uint8 else v
    return (v - blockmean_f(v))[:, 1:].reshape(len(v), 2, F, *v.shape[2:])
# 1. temporal PCA of the real within-block change
d = dev(Rtr); M = d.transpose(2, 0, 1, 3, 4, 5).reshape(F, -1); s = np.linalg.svd(M @ M.T, compute_uv=False)
res["pca_share_k1_k2_k3"] = [round(float(s[:i].sum() / s.sum()), 3) for i in (1, 2, 3)]
U = np.linalg.svd(M @ M.T)[0]; prof = U[:, 0]; res["profile_1"] = [round(float(x), 3) for x in prof]; print(res, flush=True)
Rf = Rva.astype(np.float32) / 127.5 - 1; bm = blockmean_f(Rf); dv = dev(Rva)
amp = np.einsum("nbj...,j->nb...", dv, prof)
ramp = bm.copy(); ramp[:, 1:] += np.einsum("nb...,j->nbj...", amp, prof).reshape(len(Rf), 16, *Rf.shape[2:])
sc("oracle_ramp_per_pixel", ramp)
# 3. cross-fade oracle: alpha_j for block t uses (mean of next - mean of previous); edges use the one neighbour
def keys(v): return np.stack([v[:, 0], v[:, 1:9].mean(1), v[:, 9:17].mean(1)], 1)
def crossfade(K, alpha):
    out = np.zeros((len(K), 17) + K.shape[2:], np.float32); out[:, 0] = K[:, 0]
    diffs = {1: K[:, 2] - K[:, 0], 2: K[:, 2] - K[:, 1]}
    for t in (1, 2):
        for j in range(F): out[:, 1 + F * (t - 1) + j] = K[:, t] + alpha[t - 1, j] * diffs[t]
    return out
def fit_alpha(Kr, R):
    dvr = dev(R); a = np.zeros((2, F))
    diffs = {1: Kr[:, 2] - Kr[:, 0], 2: Kr[:, 2] - Kr[:, 1]}
    for t in (1, 2):
        for j in range(F): a[t - 1, j] = (dvr[:, t - 1, j] * diffs[t]).sum() / (diffs[t] ** 2).sum()
    return a
Rtrf = Rtr.astype(np.float32) / 127.5 - 1; alpha_or = fit_alpha(keys(Rtrf), Rtr); res["alpha_oracle"] = alpha_or.round(3).tolist()
sc("oracle_crossfade", crossfade(keys(Rf), alpha_or))
# code rules
W0, _ = fit(Ztr, Rtr, [0], [0]); W1, _ = fit(Ztr, Rtr, [0], [1, 2], still=True)
still_va = decode(Zva, W0, W1, [0], still=True); still_tr = decode(Ztr, W0, W1, [0], still=True)
sc("still_table", still_va)
alpha_c = fit_alpha(keys(still_tr), Rtr); res["alpha_code"] = alpha_c.round(3).tolist()
sc("still+crossfade_code", crossfade(keys(still_va), alpha_c))
# ramp amplitude table: target = projection of each block's change on the shared profile, per pixel (32x32x3 per voxel)
def ramp_targets(R, t):
    dvt = dev(R)[:, t - 1]; a = np.einsum("nj...,j->n...", dvt, prof)        # (n, H, W, 3)
    n, H, W, _ = a.shape
    return a.reshape(n, H // P, P, W // P, P, 3).transpose(0, 1, 3, 2, 4, 5).reshape(n, H // P, W // P, -1)
for taps in ([0], [-1, 0, 1]):
    A = 0; B = 0
    for t in (1, 2):
        for i in range(0, len(Ztr), 8):
            x = X_of(Ztr[i:i + 8], t, taps).reshape(-1, 128 * len(taps) + 1); y = ramp_targets(Rtr[i:i + 8], t).reshape(len(x), -1)
            A = A + x.T @ x; B = B + x.T @ y
    for lam in (1e-3, 1e-2, 1e-1):
        A2 = A.copy(); A2[np.diag_indices_from(A2)] += lam * np.trace(A2) / len(A2); Wr = np.linalg.solve(A2, B)
        out = still_va.copy()
        for t in (1, 2):
            a = unY(X_of(Zva, t, taps) @ Wr, 1, 256, 256)[:, 0]
            out[:, 1 + F * (t - 1):1 + F * t] += np.einsum("n...,j->nj...", a, prof)
        sc(f"still+ramp_table_taps{len(taps)}_lam{lam}", out)
print("MOTION2_DONE")
