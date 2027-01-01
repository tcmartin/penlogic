"""Round 4 on video motion: an explicit motion field read from the latents.
Round 2 found that the change inside an 8-frame block is mostly one step-like profile (first half vs second half,
56% of the change; a per-pixel amplitude on it gives 28.4 dB against 25.8 for a still oracle).
Here the per-pixel amplitude is modelled as optical flow on the block image: a(x) = -(vx dS/dx + vy dS/dy) + c,
with (vx, vy, c) constant over each 32x32 voxel (per colour for c).
  oracle_flow : (vx, vy, c) fitted per voxel from the real frames, applied to the real block image
  code_flow   : a linear table from the latents (t-1..t+1) predicts (vx, vy, c); applied to the still table's image
Training clips: the 24 decoded ones (target: real decoder) plus encoded-only ones if present (target: original)."""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from video_motion import psnr, motion_snr, blockmean_f, fit, decode, X_of, tou8, F, P, D, S
t00 = time.time()
PROF = np.array([-0.458, -0.426, -0.244, -0.133, 0.006, 0.354, 0.445, 0.457], np.float32)   # round 2 profile
def load_train():
    Z = np.load(f"{D}/v25_train_lat.npy").astype(np.float32); R = np.load(f"{D}/v25_train_rec.npy"); k = R.reshape(len(R), -1).any(1)
    Z, R = Z[k], R[k]
    if os.path.exists(f"{D}/v25_more_lat.npy"):
        Z2 = np.load(f"{D}/v25_more_lat.npy").astype(np.float32); mi = json.load(open(f"{D}/v25_more_idx.json"))
        ok = np.abs(Z2).reshape(len(Z2), -1).sum(1) > 0
        if ok.any():
            Z = np.concatenate([Z, Z2[ok]]); R = np.concatenate([R, np.asarray(np.load(f"{S}/train_vid.npy", mmap_mode="r")[list(np.array(mi)[ok])])])
    if os.path.exists(f"{D}/v25_new_lat.npy"):
        Z3 = np.load(f"{D}/v25_new_lat.npy").astype(np.float32); ok3 = np.abs(Z3).reshape(len(Z3), -1).sum(1) > 0
        Z = np.concatenate([Z, Z3[ok3]]); R = np.concatenate([R, np.load(f"{D}/v25_new_vid.npy")[ok3]])
    return Z, R
Ztr, Rtr = load_train()
Zva = np.load(f"{D}/v25_val_lat.npy").astype(np.float32); Rva = np.load(f"{D}/v25_val_rec.npy"); k = Rva.reshape(len(Rva), -1).any(1); Zva, Rva = Zva[k], Rva[k]
res = {"n_train": len(Ztr)}; print(res, flush=True)
def sc(name, out):
    o = tou8(out); res[name] = dict(psnr=round(float(psnr(o, Rva)), 2), motion_snr=round(motion_snr(o, Rva), 2))
    print(name, res[name], f"{time.time()-t00:.0f}s", flush=True); json.dump(res, open(f"{D}/video_motion4.json", "w"), indent=1)
def grads(img):            # (..., H, W, 3) -> gy, gx (central differences)
    gy = np.zeros_like(img); gx = np.zeros_like(img)
    gy[..., 1:-1, :, :] = (img[..., 2:, :, :] - img[..., :-2, :, :]) / 2; gx[..., :, 1:-1, :] = (img[..., :, 2:, :] - img[..., :, :-2, :]) / 2
    return gy, gx
def vox(a):                # (n, H, W, 3) -> (n, 8, 8, 32*32, 3)
    n, H, W, C = a.shape; return a.reshape(n, H // P, P, W // P, P, C).transpose(0, 1, 3, 2, 4, 5).reshape(n, H // P, W // P, P * P, C)
def unvox(a, H=256, W=256):
    n = a.shape[0]; return a.reshape(n, H // P, W // P, P, P, -1).transpose(0, 1, 3, 2, 4, 5).reshape(n, H, W, -1)
def flow_params(Rf, t):
    """per voxel least squares of the real amplitude on [-gx, -gy, 1(per colour)] -> (n, 8, 8, 5): vy, vx, c_r, c_g, c_b."""
    blk = Rf[:, 1 + F * (t - 1):1 + F * t]; m = blk.mean(1); a = np.einsum("nj...,j->n...", blk - m[:, None], PROF)
    gy, gx = grads(m); A = np.stack([-vox(gy), -vox(gx)], -1)          # (n,8,8,1024,3,2)
    n = len(m); Y = vox(a)
    D_ = np.concatenate([A.reshape(n, 8, 8, -1, 2), np.zeros((n, 8, 8, 3072, 3), np.float32)], -1)
    for c in range(3): D_[:, :, :, c::3, 2 + c] = 1
    G = np.einsum("...ki,...kj->...ij", D_, D_) + 1e-4 * np.eye(5); b = np.einsum("...ki,...k->...i", D_, Y.reshape(n, 8, 8, -1))
    return np.linalg.solve(G, b[..., None])[..., 0], m
def apply(m, p):
    gy, gx = grads(m); a = -(vox(gy) * p[..., 0][..., None, None] + vox(gx) * p[..., 1][..., None, None]) + p[..., 2:5][..., None, :]
    return unvox(a)
def compose(base, params_by_t):
    out = base.copy()
    for t, (m, p) in params_by_t.items():
        amp = apply(m, p)
        out[:, 1 + F * (t - 1):1 + F * t] = m[:, None] + amp[:, None] * PROF[None, :, None, None, None]
    return out
Rf = Rva.astype(np.float32) / 127.5 - 1
sc("oracle_flow", compose(Rf, {t: flow_params(Rf, t)[::-1] for t in (1, 2)}))
# code: still table for the block images, then a table predicting the flow parameters
W0, _ = fit(Ztr, Rtr, [0], [0]); W1, _ = fit(Ztr, Rtr, [0], [1, 2], still=True)
still_va = decode(Zva, W0, W1, [0], still=True); sc("still_table", still_va)
for taps in ([0], [-1, 0, 1]):
    A = 0; B = 0
    for i in range(0, len(Ztr), 8):
        Rfi = Rtr[i:i + 8].astype(np.float32) / 127.5 - 1
        for t in (1, 2):
            p, _ = flow_params(Rfi, t); x = X_of(Ztr[i:i + 8], t, taps).reshape(-1, 128 * len(taps) + 1)
            A = A + x.T @ x; B = B + x.T @ p.reshape(-1, 5)
    for lam in (1e-2, 1e-1, 1.0):
        A2 = A.copy(); A2[np.diag_indices_from(A2)] += lam * np.trace(A2) / len(A2); Wf = np.linalg.solve(A2, B)
        pt = {t: (still_va[:, 1 + F * (t - 1)], (X_of(Zva, t, taps) @ Wf).astype(np.float32)) for t in (1, 2)}
        sc(f"code_flow_taps{len(taps)}_lam{lam}", compose(still_va, pt))
print("MOTION4_DONE")
