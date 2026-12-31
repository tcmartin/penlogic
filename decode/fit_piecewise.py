"""Piecewise-linear table decoder: sort every latent pixel into one of K groups by its own
16 latent values (k-means), and give each group its own 3x3-neighbourhood linear table.
Groups are blended softly (weights from distance to the group centres) to avoid seams.
Tests whether the decoder's nonlinearity is 'a few different linear regimes'."""
import json, sys, numpy as np
from fit_decoder import inputs, targets, untarget, psnr, quantise

D = "/srv/ai/projects/nonneural-visual/vae_flux"

def centre(Z):
    n, C, h, w = Z.shape
    return Z.transpose(0, 2, 3, 1).reshape(-1, C)

def kmeans(X, K, it=20, seed=0):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), K, replace=False)].copy()
    for _ in range(it):
        a = np.concatenate([np.argmin(((X[s:s + 50000, None] - C[None]) ** 2).sum(-1), 1) for s in range(0, len(X), 50000)])
        for k in range(K):
            m = a == k
            if m.any():
                C[k] = X[m].mean(0)
    return C

def weights(c, C, temp):
    d = ((c[:, None] - C[None]) ** 2).sum(-1)
    d = d - d.min(1, keepdims=True)
    w = np.exp(-d / temp)
    return (w / w.sum(1, keepdims=True)).astype(np.float32)

if __name__ == "__main__":
    r = 1
    Ztr = np.load(f"{D}/train_lat.npy").astype(np.float32); Rtr = np.load(f"{D}/train_rec.npy", mmap_mode="r")
    Zva = np.load(f"{D}/val_lat.npy").astype(np.float32); Rva = np.load(f"{D}/val_rec.npy")
    shape = Rva.shape[1:3]
    sample = centre(Ztr)[np.random.default_rng(1).choice(len(Ztr) * 1024, 200000, replace=False)]
    temp = float(np.median(((sample[:2000, None] - sample[None, :200]) ** 2).sum(-1))) * 0.05
    res = []
    for K in (4, 16, 64):
        C = kmeans(sample, K)
        nin = 16 * (2 * r + 1) ** 2 + 1
        A = np.zeros((K, nin, nin)); B = np.zeros((K, nin, 192))
        for s in range(0, len(Ztr), 32):
            z = Ztr[s:s + 32]
            X = inputs(z, r, False); Y = targets(Rtr[s:s + 32])
            Wt = weights(centre(z), C, temp)
            for k in range(K):
                m = Wt[:, k] > 1e-3
                if m.any():
                    xs = X[m] * Wt[m, k:k + 1]
                    A[k] += xs.T.astype(np.float64) @ X[m]; B[k] += xs.T.astype(np.float64) @ Y[m]
        Ws = np.stack([np.linalg.solve(A[k] + 1e-3 * np.trace(A[k]) / nin * np.eye(nin) + 1e-6 * np.eye(nin), B[k]) for k in range(K)]).astype(np.float32)
        for bits in (32, 8, 4):
            Wq = np.stack([quantise(w, bits) for w in Ws])
            outs = []
            for s in range(0, len(Zva), 32):
                z = Zva[s:s + 32]; X = inputs(z, r, False); Wt = weights(centre(z), C, temp)
                Y = sum(Wt[:, k:k + 1] * (X @ Wq[k]) for k in range(K))
                outs.append(untarget(Y, len(z), *shape))
            out = np.concatenate(outs)
            row = {"groups": K, "radius": r, "bits": bits, "numbers": int(Ws.size + C.size), "bytes": int(Ws.size * min(bits, 16) // 8 + C.size * 2),
                   "psnr_vs_vae": round(psnr(out, Rva), 2)}
            res.append(row); print(json.dumps(row), flush=True)
        np.savez(f"{D}/piecewise_K{K}.npz", C=C, W=Ws, temp=temp)
    json.dump(res, open("/home/trevor/Projects/Research/nonneural-visual/decode/piecewise_results.json", "w"), indent=1)
