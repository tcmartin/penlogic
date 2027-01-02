"""Code-only stand-in for the LTX-2 video VAE decoder: each latent voxel (128 numbers) paints a
block of 8 frames x 32 x 32 pixels (the first latent frame paints 1 frame). Fitted by ridge
regression to the real decoder's output on training clips; scored on held-out clips.
Also asks what the fitted table says about time: how much of each latent channel's block is a
still picture, and how much changes across the 8 frames."""
import json, sys, numpy as np

D = "/srv/ai/projects/nonneural-visual/vae_ltx2"
F, P = 8, 32

def psnr(a, b):
    m = ((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean()
    return 10 * np.log10(255 ** 2 / m)

def X_of(Z, r):
    """Z (n,C,t,h,w) -> per latent voxel inputs (n,t,h,w, C*(2r+1)^2+1)."""
    n, C, t, h, w = Z.shape
    Pd = np.pad(Z, ((0, 0), (0, 0), (0, 0), (r, r), (r, r)), mode="edge")
    cols = [Pd[:, :, :, dy:dy + h, dx:dx + w] for dy in range(2 * r + 1) for dx in range(2 * r + 1)]
    X = np.concatenate(cols, 1).transpose(0, 2, 3, 4, 1)
    return np.concatenate([X, np.ones(X.shape[:-1] + (1,), X.dtype)], -1).astype(np.float32)

def Y_of(V, t):
    """V (n,T,H,W,3) uint8 -> targets for latent frame t: (n, h, w, frames*P*P*3)."""
    fr = V[:, :1] if t == 0 else V[:, 1 + F * (t - 1):1 + F * t]
    n, f, H, W, _ = fr.shape
    y = fr.reshape(n, f, H // P, P, W // P, P, 3).transpose(0, 2, 4, 1, 3, 5, 6).reshape(n, H // P, W // P, -1)
    return y.astype(np.float32) / 127.5 - 1

def unY(y, f, H, W):
    n = y.shape[0]
    v = y.reshape(n, H // P, W // P, f, P, P, 3).transpose(0, 3, 1, 4, 2, 5, 6).reshape(n, f, H, W, 3)
    return ((v + 1) * 127.5).clip(0, 255).round().astype(np.uint8)

def fit(Z, R, r, first, lam=1e-3):
    X = X_of(Z, r)
    ts = [0] if first else list(range(1, Z.shape[2]))
    A = 0; B = 0
    for t in ts:
        x = X[:, t].reshape(-1, X.shape[-1]).astype(np.float64); y = Y_of(R, t).reshape(len(x), -1)
        A = A + x.T @ x; B = B + x.T @ y
    A[np.diag_indices_from(A)] += lam * np.trace(A) / len(A)
    return np.linalg.solve(A, B).astype(np.float32)

def decode(Z, W0, W1, r, H, Wd):
    X = X_of(Z, r)
    out = [unY((X[:, 0] @ W0), 1, H, Wd)]
    for t in range(1, Z.shape[2]):
        out.append(unY(X[:, t] @ W1, F, H, Wd))
    return np.concatenate(out, 1)

def quant(W, bits):
    q = 2 ** (bits - 1) - 1; s = np.abs(W).max(0, keepdims=True) / q
    return np.round(W / s).clip(-q, q) * s

if __name__ == "__main__":
    Ztr = np.load(f"{D}/train_lat.npy").astype(np.float32); Rtr = np.load(f"{D}/train_rec.npy")
    Zva = np.load(f"{D}/val_lat.npy").astype(np.float32); Rva = np.load(f"{D}/val_rec.npy"); Vva = np.load(f"{D}/val_vid.npy")
    info = json.load(open(f"{D}/clips.json"))
    H, Wd = Rva.shape[2:4]
    res = [{"model": "real LTX-2 VAE", "psnr_vs_original": round(psnr(Rva, Vva), 2), "latent_shape": list(Zva.shape[1:]),
            "pixels_per_latent_number": round(Vva[0].size / Zva[0].size, 1)}]
    print(json.dumps(res[0]), flush=True)
    for r in (0, 1):
        W0 = fit(Ztr, Rtr, r, True); W1 = fit(Ztr, Rtr, r, False)
        for bits in (32, 8, 4):
            a, b = (W0, W1) if bits == 32 else (quant(W0, bits), quant(W1, bits))
            out = decode(Zva, a, b, r, H, Wd)
            per = {}
            for name in sorted({c[0] for c in info["val"]}):
                m = np.array([c[0] == name for c in info["val"]])
                per[name] = round(psnr(out[m], Rva[m]), 2)
            row = {"radius": r, "bits": bits, "numbers": int(W0.size + W1.size), "bytes": int((W0.size + W1.size) * min(bits, 16) // 8),
                   "psnr_vs_vae": round(psnr(out, Rva), 2), "psnr_vs_original": round(psnr(out, Vva), 2), "by_video_vs_vae": per}
            res.append(row); print(json.dumps(row), flush=True)
        np.save(f"{D}/table_r{r}_first.npy", W0); np.save(f"{D}/table_r{r}_rest.npy", W1)
        if r == 0:
            np.save(f"{D}/val_table_r0.npy", out[:4])
            # time structure of what each channel paints: block (8, 32, 32, 3) per channel
            blk = W1[:128].reshape(128, F, P, P, 3)
            still = blk.mean(1, keepdims=True)
            e_still = (still ** 2).sum((1, 2, 3, 4)) * F; e_all = (blk ** 2).sum((1, 2, 3, 4))
            share = e_still / e_all
            # temporal profile of the moving part: SVD over frames
            mov = (blk - still).transpose(1, 0, 2, 3, 4).reshape(F, -1)
            s = np.linalg.svd(mov, compute_uv=False) ** 2
            res.append({"analysis": "time", "still_share_median": round(float(np.median(share)), 3),
                        "channels_mostly_still_over_0.9": int((share > 0.9).sum()), "channels_mostly_moving_below_0.5": int((share < 0.5).sum()),
                        "moving_part_energy_by_temporal_component": [round(float(x), 3) for x in s / s.sum()]})
            print(json.dumps(res[-1]), flush=True)
    json.dump(res, open("/home/trevor/Projects/Research/nonneural-visual/video/ltx_results.json", "w"), indent=1)
