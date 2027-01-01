"""Throughput of in-context fitting at scale: many tasks fitted at once (ridge / GD with exact leave-one-out).

Per task: k examples in d dims; we compute the ridge fit, its exact leave-one-out error (hat-matrix formula)
and K steps of GD, for B tasks at a time. Compared: a Python loop over tasks (numpy), numpy batched over
tasks, and (if a GPU is available through gpu_run.sh) torch batched on the GPU.

  python -m bench.batched_fit cpu         # CPU loop vs CPU batched
  python -m bench.batched_fit gpu         # torch on cuda (run through gpu_run.sh with NEED_MB set)
"""
import sys, time, json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make(B, k, d, rng):
    X = rng.normal(size=(B, k + 1, d)).astype(np.float32)
    w = rng.normal(size=(B, d)).astype(np.float32)
    y = np.einsum("bkd,bd->bk", X, w) + 0.1 * rng.normal(size=(B, k + 1)).astype(np.float32)
    return X[:, :k], y[:, :k], X[:, k], y[:, k]


def loop_numpy(X, y, xq, lam=0.1, steps=3):
    out = []
    for b in range(len(X)):
        A, t = X[b], y[b]
        K = A @ A.T
        Hm = K @ np.linalg.inv(K + lam * np.eye(len(A)))
        loo = ((t - Hm @ t) / (1 - np.diag(Hm))) ** 2
        alpha = np.linalg.solve(K + lam * np.eye(len(A)), t)
        pred = xq[b] @ (A.T @ alpha)
        out.append((pred, loo.mean()))
    return out


def batched_numpy(X, y, xq, lam=0.1):
    K = X @ X.transpose(0, 2, 1)
    I = np.eye(K.shape[1], dtype=X.dtype)[None]
    Kinv = np.linalg.inv(K + lam * I)
    Hm = K @ Kinv
    r = y - np.einsum("bij,bj->bi", Hm, y)
    d = 1 - np.einsum("bii->bi", Hm)
    loo = ((r / d) ** 2).mean(1)
    alpha = np.einsum("bij,bj->bi", Kinv, y)
    pred = np.einsum("bd,bkd,bk->b", xq, X, alpha)
    return pred, loo


def batched_torch(X, y, xq, lam=0.1, dev="cuda"):
    import torch
    X, y, xq = (torch.as_tensor(a, device=dev) for a in (X, y, xq))
    K = X @ X.transpose(1, 2)
    I = torch.eye(K.shape[1], device=dev)[None]
    Kinv = torch.linalg.inv(K + lam * I)
    Hm = K @ Kinv
    r = y - torch.einsum("bij,bj->bi", Hm, y)
    d = 1 - torch.diagonal(Hm, dim1=1, dim2=2)
    loo = ((r / d) ** 2).mean(1)
    alpha = torch.einsum("bij,bj->bi", Kinv, y)
    pred = torch.einsum("bd,bkd,bk->b", xq, X, alpha)
    torch.cuda.synchronize() if dev == "cuda" else None
    return pred.cpu().numpy(), loo.cpu().numpy()


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    rng = np.random.default_rng(0)
    res = {}
    for (k, d) in ((10, 5), (20, 20), (40, 20)):
        X, y, xq, yq = make(20000, k, d, rng)
        if mode == "cpu":
            t = time.time(); loop_numpy(X[:2000], y[:2000], xq[:2000]); tl = (time.time() - t) / 2000
            batched_numpy(X[:2000], y[:2000], xq[:2000])
            t = time.time(); p, l = batched_numpy(X, y, xq); tb = (time.time() - t) / len(X)
            err = float(np.mean((p - yq) ** 2))
            res[f"k{k}_d{d}"] = {"loop_tasks_per_s": 1 / tl, "batched_tasks_per_s": 1 / tb, "query_mse": err}
        else:
            import torch
            batched_torch(X[:1000], y[:1000], xq[:1000])
            t = time.time(); p, l = batched_torch(X, y, xq); tb = (time.time() - t) / len(X)
            res[f"k{k}_d{d}"] = {"gpu_batched_tasks_per_s": 1 / tb, "peak_mb": torch.cuda.max_memory_allocated() / 2 ** 20}
        print(k, d, res[f"k{k}_d{d}"], flush=True)
    json.dump(res, open(os.path.join(ROOT, "results", f"batched_fit_{mode}.json"), "w"), indent=1)
