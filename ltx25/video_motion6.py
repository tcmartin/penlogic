"""Round 6 on video: reduced-rank tables. Data is the limit (round 3: the in-sample ceiling is 1.2 dB above the
held-out score), so constrain the block table to a rank-r output space: W_r = W V_r V_r^T, with V_r the top right
singular vectors of the fitted training outputs X W (computed cheaply as the SVD of chol(X^T X)^T W).
Training: the 66 clips of round 4 (24 decoded + 42 encoded-only). Scored on the 21 held-out clips."""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from video_motion import psnr, motion_snr, X_of, Y_of, unY, tou8, decode, F, P, D
import json
S = "/srv/ai/projects/nonneural-visual/vae_ltx2"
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
t00 = time.time(); res = {}
Ztr, Rtr = load_train()
Zva = np.load(f"{D}/v25_val_lat.npy").astype(np.float32); Rva = np.load(f"{D}/v25_val_rec.npy"); k = Rva.reshape(len(Rva), -1).any(1); Zva, Rva = Zva[k], Rva[k]
def sc(name, out):
    o = tou8(out); res[name] = dict(psnr=round(float(psnr(o, Rva)), 2), motion_snr=round(motion_snr(o, Rva), 2))
    print(name, res[name], f"{time.time()-t00:.0f}s", flush=True); json.dump(res, open(f"{D}/video_motion6.json", "w"), indent=1)
for taps in ([0], [-1, 0, 1]):
    for ts, first in (([0], True), ([1, 2], False)):
        A = 0; B = 0
        for t in ts:
            for i in range(0, len(Ztr), 8):
                x = X_of(Ztr[i:i + 8], t, taps).reshape(-1, 128 * len(taps) + 1); y = Y_of(Rtr[i:i + 8], t).astype(np.float64).reshape(len(x), -1)
                A = A + x.T @ x; B = B + x.T @ y
        A[np.diag_indices_from(A)] += 1e-2 * np.trace(A) / len(A)
        W = np.linalg.solve(A, B); Lc = np.linalg.cholesky(A)
        _, s, Vt = np.linalg.svd(Lc.T @ W, full_matrices=False)
        if first: W0, Vt0 = W, Vt
        else: W1, Vt1 = W, Vt
    for r in (32, 64, 128, 256, 9999):
        a = W0 if r >= Vt0.shape[0] else W0 @ Vt0[:r].T @ Vt0[:r]; b = W1 if r >= Vt1.shape[0] else W1 @ Vt1[:r].T @ Vt1[:r]
        sc(f"taps{len(taps)}_rank{r}", decode(Zva, a.astype(np.float32), b.astype(np.float32), taps))
print("MOTION6_DONE")
