# Copy of nonneural-vision/kmeans_features.py with the k-means step chunked in float32.
# The original built a 400k x 1600 float64 matrix (5 GB, twice) and was OOM-killed on Dec 31.
"""Single-layer k-means feature learning (Coates & Ng, 2011): no neural network, only statistics.
1. sample 6x6 colour patches from training images, normalise and ZCA-whiten them
2. k-means into K visual words
3. encode every patch with the triangle activation max(0, mean_dist - dist_k)
4. sum-pool over a 2x2 + 1x1 grid, then a ridge classifier"""
import glob, os, sys, time, numpy as np
from concurrent.futures import ProcessPoolExecutor
import sys; sys.path.insert(0, "/home/trevor/Projects/Research/nonneural-vision"); from features import load

SIZE, P, STRIDE = 96, 6, 2

def patches(x, stride=STRIDE):
    n = (x.shape[0] - P) // stride + 1
    idx = np.arange(n) * stride
    return np.stack([x[i:i + P, j:j + P].ravel() for i in idx for j in idx]).astype(np.float32), n

def norm(p):
    p = p - p.mean(1, keepdims=True)
    return p / np.sqrt(p.var(1, keepdims=True) + 0.01)

_M = None
def init(path):
    global _M
    d = np.load(path)
    _M = (d["mean"], d["W"], d["C"], (d["C"] ** 2).sum(1))

def encode(path):
    mean, W, C, C2 = _M
    x = load(path, SIZE)
    p, n = patches(x)
    z = (norm(p) - mean) @ W
    d = np.sqrt(np.maximum((z ** 2).sum(1, keepdims=True) - 2 * z @ C.T + C2, 0))
    f = np.maximum(d.mean(1, keepdims=True) - d, 0).reshape(n, n, -1)
    h = n // 2
    pools = [f.sum((0, 1))] + [f[a, b].sum((0, 1)) for a in (slice(0, h), slice(h, n)) for b in (slice(0, h), slice(h, n))]
    v = np.concatenate(pools)
    return np.sqrt(v)

if __name__ == "__main__":
    root, K, workers = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    classes = sorted(os.listdir(f"{root}/train"))
    files = {s: [(f, i) for i, c in enumerate(classes) for f in sorted(glob.glob(f"{root}/{s}/{c}/*"))] for s in ("train", "val")}
    rng = np.random.default_rng(0)
    t0 = time.time()
    sample = rng.choice(len(files["train"]), 4000, replace=False)
    pts = []
    for i in sample:
        p, _ = patches(load(files["train"][i][0], SIZE), 1)
        pts.append(p[rng.choice(len(p), 100, replace=False)])
    X = norm(np.concatenate(pts)).astype(np.float32)
    mean = X.mean(0)
    cov = np.cov(X - mean, rowvar=False)
    e, V = np.linalg.eigh(cov)
    W = V @ np.diag(1 / np.sqrt(e + 0.1)) @ V.T
    W = W.astype(np.float32); Z = ((X - mean) @ W).astype(np.float32)
    C = Z[rng.choice(len(Z), K, replace=False)].copy()
    for it in range(15):
        a = np.concatenate([np.argmax(Z[s:s + 20000] @ C.T - 0.5 * (C ** 2).sum(1), 1) for s in range(0, len(Z), 20000)])
        for k in range(K):
            m = a == k
            C[k] = Z[m].mean(0) if m.any() else Z[rng.integers(len(Z))]
    np.savez("kmeans_dict.npz", mean=mean, W=W, C=C)
    print("dictionary", C.shape, round(time.time() - t0), "s", flush=True)
    out = {}
    with ProcessPoolExecutor(workers, initializer=init, initargs=("kmeans_dict.npz",)) as ex:
        for s in ("train", "val"):
            out[s] = (np.array(list(ex.map(encode, [f for f, _ in files[s]], chunksize=32))), np.array([y for _, y in files[s]]))
    Xtr, ytr = out["train"]; Xva, yva = out["val"]
    print("features", Xtr.shape, round(time.time() - t0), "s", flush=True)
    np.savez_compressed(f"features_kmeans{K}.npz", Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva)
    def fit(X, y, lam):
        mu, sd = X.mean(0), X.std(0) + 1e-6
        A = (X - mu) / sd
        Wr = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (np.eye(len(classes))[y] * 2 - 1))
        return lambda Q: np.argmax(((Q - mu) / sd) @ Wr, 1)
    idx = rng.permutation(len(ytr)); cut = len(idx) // 5
    best = max((300, 1000, 3000, 10000, 30000), key=lambda l: (fit(Xtr[idx[cut:]], ytr[idx[cut:]], l)(Xtr[idx[:cut]]) == ytr[idx[:cut]]).mean())
    print("ridge", best, "val accuracy", (fit(Xtr, ytr, best)(Xva) == yva).mean(), flush=True)
