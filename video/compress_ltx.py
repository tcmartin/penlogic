"""Shrink the LTX-2 linear decoder table using what it showed:
  each latent channel paints a block that is mostly a still picture (91% of energy), and the
  moving part is mostly one ramp over the 8 frames (82% of the moving energy).
So store, per channel: a still 32x32x3 patch + K moving patterns, and K shared 8-frame time
curves; optionally store the patches at half resolution and upsample. Score each version on the
held-out clips against the real VAE output, with the size in bytes at 6 bits per number."""
import json, numpy as np
from fit_ltx import X_of, unY, psnr, F, P

D = "/srv/ai/projects/nonneural-visual/vae_ltx2"

def structured(W1, K, half):
    n = W1.shape[0]
    blk = W1.reshape(n, F, P, P, 3)
    still = blk.mean(1)
    mov = (blk - still[:, None]).transpose(1, 0, 2, 3, 4).reshape(F, -1)
    U, s, Vt = np.linalg.svd(mov, full_matrices=False)
    curves = U[:, :K]                                       # (8, K) shared time curves
    pats = (s[:K, None] * Vt[:K]).reshape(K, n, P, P, 3)    # per-channel moving patterns
    if half:
        def down_up(a):
            sh = a.shape
            d = a.reshape(sh[:-3] + (P // 2, 2, P // 2, 2, 3)).mean((-4, -2))
            return np.repeat(np.repeat(d, 2, -3), 2, -2)
        still = down_up(still); pats = down_up(pats)
    blk2 = still[:, None] + np.einsum("tk,knhwc->nthwc", curves, pats)
    numbers = still.size // (4 if half else 1) + pats.size // (4 if half else 1) + curves.size
    return blk2.reshape(n, -1).astype(np.float32), int(numbers)

if __name__ == "__main__":
    Zva = np.load(f"{D}/val_lat.npy").astype(np.float32); Rva = np.load(f"{D}/val_rec.npy")
    W0 = np.load(f"{D}/table_r0_first.npy"); W1 = np.load(f"{D}/table_r0_rest.npy")
    X = X_of(Zva, 0); H, Wd = Rva.shape[2:4]
    res = []
    for K, half in ((8, False), (2, False), (1, False), (0, False), (1, True), (0, True)):
        W1s, nums = structured(W1, K, half)
        out = [unY(X[:, 0] @ W0, 1, H, Wd)] + [unY(X[:, t] @ W1s, F, H, Wd) for t in range(1, Zva.shape[2])]
        out = np.concatenate(out, 1)
        p = np.mean([psnr(out[i], Rva[i]) for i in range(len(out))])
        row = {"time_curves": K, "half_res_patches": half, "numbers_rest_table": nums, "numbers_first_frame_table": int(W0.size),
               "bytes_at_6bit_total": int((nums + W0.size) * 6 // 8), "psnr_vs_vae_mean_per_clip": round(float(p), 2)}
        res.append(row); print(json.dumps(row), flush=True)
    json.dump(res, open("/home/trevor/Projects/Research/nonneural-visual/video/compress_ltx.json", "w"), indent=1)
