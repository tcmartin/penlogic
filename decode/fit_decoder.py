"""Fit code-only stand-ins for the VAE decoder and score them on held-out images.

Each stand-in maps the latent values around one latent pixel to the 8x8 RGB patch it covers:
  radius 0: one latent pixel (16 numbers) -> patch;  radius 1: 3x3 latent pixels -> patch; etc.
Optionally the inputs get a few fixed nonlinear extras (squares, |z|) so a table can bend.
Fitted by closed-form ridge regression to the real decoder's output on training images.
Then every table is quantised to b bits and scored again, to get a size-vs-quality curve."""
import json, sys, numpy as np

D = "/srv/ai/projects/nonneural-visual/vae_flux"

def psnr(a, b):
    a = a.reshape(len(a), -1); b = b.reshape(len(b), -1)
    m = np.concatenate([((a[i:i + 16].astype(np.float32) - b[i:i + 16].astype(np.float32)) ** 2).mean(1)
                        for i in range(0, len(a), 16)]).mean()          # chunked: no full float64 copies
    return float(10 * np.log10(255 ** 2 / m))

def inputs(Z, r, extra):
    """Z (n,C,h,w) -> (n*h*w, C*(2r+1)^2 [+extras] + 1)."""
    n, C, h, w = Z.shape
    P = np.pad(Z, ((0, 0), (0, 0), (r, r), (r, r)), mode="edge")
    cols = [P[:, :, dy:dy + h, dx:dx + w] for dy in range(2 * r + 1) for dx in range(2 * r + 1)]
    X = np.concatenate(cols, 1)                                   # (n, C*k, h, w)
    X = X.transpose(0, 2, 3, 1).reshape(n * h * w, -1)
    feats = [X]
    if extra:
        c = Z.transpose(0, 2, 3, 1).reshape(n * h * w, C)
        feats += [c ** 2, np.abs(c), np.tanh(c)]
    feats.append(np.ones((len(X), 1), X.dtype))
    return np.concatenate(feats, 1).astype(np.float32)

def targets(R, f=8):
    n, H, W, _ = R.shape
    return R.reshape(n, H // f, f, W // f, f, 3).transpose(0, 1, 3, 2, 4, 5).reshape(n * (H // f) * (W // f), f * f * 3).astype(np.float32) / 127.5 - 1

def untarget(Y, n, H, W, f=8):
    return ((Y.reshape(n, H // f, W // f, f, f, 3).transpose(0, 1, 3, 2, 4, 5).reshape(n, H, W, 3) + 1) * 127.5).clip(0, 255).round().astype(np.uint8)

def fit(Ztr, Rtr, r, extra, lam=1e-3, chunk=64):
    A = None
    for s in range(0, len(Ztr), chunk):
        X = inputs(Ztr[s:s + chunk], r, extra); Y = targets(Rtr[s:s + chunk])
        if A is None:
            A = np.zeros((X.shape[1],) * 2); Bm = np.zeros((X.shape[1], Y.shape[1]))
        A += X.T.astype(np.float64) @ X; Bm += X.T.astype(np.float64) @ Y
    A[np.diag_indices_from(A)] += lam * np.trace(A) / len(A)
    return np.linalg.solve(A, Bm).astype(np.float32)

def quantise(W, bits):
    if bits >= 32:
        return W
    q = 2 ** (bits - 1) - 1
    s = np.abs(W).max(0, keepdims=True) / q                      # one scale per output value
    return np.round(W / s).clip(-q, q) * s

def apply(Z, W, r, extra, shape):
    out = []
    for s in range(0, len(Z), 64):
        z = Z[s:s + 64]
        out.append(untarget(inputs(z, r, extra) @ W, len(z), *shape))
    return np.concatenate(out)

if __name__ == "__main__":
    Ztr = np.load(f"{D}/train_lat.npy").astype(np.float32); Rtr = np.load(f"{D}/train_rec.npy", mmap_mode="r")
    Zva = np.load(f"{D}/val_lat.npy").astype(np.float32); Rva = np.load(f"{D}/val_rec.npy"); Iva = np.load(f"{D}/val_img.npy")
    shape = Rva.shape[1:3]
    res = [{"model": "real VAE decoder", "psnr_vs_original": round(psnr(Rva, Iva), 2)}]
    print(json.dumps(res[0]), flush=True)
    for r, extra in ((0, False), (1, False), (1, True), (2, False), (2, True)):
        W = fit(Ztr, Rtr, r, extra)
        for bits in (32, 8, 6, 4, 3):
            Wq = quantise(W, bits)
            out = apply(Zva, Wq, r, extra, shape)
            nbytes = Wq.size * min(bits, 16) // 8 + (Wq.shape[1] * 2 if bits < 32 else 0)
            row = {"radius": r, "extras": extra, "bits": bits, "numbers": int(W.size), "bytes": int(nbytes),
                   "psnr_vs_vae": round(psnr(out, Rva), 2), "psnr_vs_original": round(psnr(out, Iva), 2)}
            res.append(row); print(json.dumps(row), flush=True)
            if bits == 32:
                np.save(f"{D}/table_r{r}{'x' if extra else ''}.npy", W)
                np.save(f"{D}/val_table_r{r}{'x' if extra else ''}.npy", out[:16])
    json.dump(res, open("/home/trevor/Projects/Research/nonneural-visual/decode/decoder_results.json", "w"), indent=1)
