"""Score filter banks on Imagenette (train -> val) with the same pooling and ridge classifier.
Banks: the real patch-embedding filters, and stand-ins rebuilt from less and less stored data:
  same Gram matrix with random filters, DCT x opponent-colour gains (one per basis function),
  a radial gain curve (22 numbers per colour channel), plain DCT, and random filters.
"Random" parts come from a fixed seed, so they cost no stored bytes."""
import json, os, sys, time, numpy as np
from gram import basis

C = "/srv/ai/projects/nonneural-visual/cache"
B = "/srv/ai/projects/nonneural-visual/banks"
STRIDE = 8

def rot(n, seed):
    q, r = np.linalg.qr(np.random.default_rng(seed).standard_normal((n, n)))
    return q * np.sign(np.diag(r))

def make_bank(kind, name="qwen35_08b"):
    """Returns filters (F, 3*k*k) acting on raw pixels in [0,1] minus 0.5, a bias, k, and stored bytes."""
    meta = json.load(open(f"{B}/{name}.json"))
    w = np.load(f"{B}/{name}.npy")
    F, _, k, _ = w.shape
    std, mean = np.array(meta["std"]), np.array(meta["mean"])
    W = (w / std[None, :, None, None]).reshape(F, -1)
    if kind == "real":
        bias_shift = W @ np.repeat(0.5 - mean, k * k)        # because the input is x - 0.5
        b = np.zeros(F) + bias_shift
        if name == "qwen35_08b":
            from safetensors import safe_open
            import glob
            for p in glob.glob("/home/trevor/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/*/*.safetensors"):
                with safe_open(p, "pt") as s:
                    if "model.visual.patch_embed.proj.bias" in s.keys():
                        b = b + s.get_tensor("model.visual.patch_embed.proj.bias").float().numpy().astype(np.float64)
        return W, b, k, W.size * 2
    if kind.startswith("int"):
        bits = int(kind[3:])
        s = np.abs(W).max(1, keepdims=True) / (2 ** (bits - 1) - 1)
        return np.round(W / s) * s, np.zeros(F), k, W.size * bits // 8 + F * 2
    Q = basis(k)                                             # (3kk, 3kk) rows = basis functions
    n = Q.shape[0]
    if kind == "same_gram":
        e, V = np.linalg.eigh(W.T @ W)
        Wg = rot(F, 1)[:, :n] @ (np.sqrt(np.maximum(e, 0))[:, None] * V.T) if F <= n else None
        return Wg, np.zeros(F), k, n * (n + 1) // 2 * 2
    if kind == "dct_gain":
        g = np.load(f"{B}/{name}_gain_diag.npy")
        return rot(F, 2)[:, :n] @ (g[:, None] * Q), np.zeros(F), k, n * 1
    if kind == "dct_gain_norot":
        g = np.load(f"{B}/{name}_gain_diag.npy")
        return g[:, None] * Q, np.zeros(F), k, n * 1
    if kind == "radial":
        curve = json.load(open(f"{B}/{name}_gain_curve.json"))
        u = np.arange(k); rad = np.round(np.hypot(u[:, None], u[None, :])).astype(int).ravel()
        g = np.concatenate([np.array(curve[c])[rad] for c in ("bright", "red_green", "blue_yellow")])
        return rot(F, 2)[:, :n] @ (g[:, None] * Q), np.zeros(F), k, sum(len(v) for v in curve.values())
    if kind == "radial_norot":
        curve = json.load(open(f"{B}/{name}_gain_curve.json"))
        u = np.arange(k); rad = np.round(np.hypot(u[:, None], u[None, :])).astype(int).ravel()
        g = np.concatenate([np.array(curve[c])[rad] for c in ("bright", "red_green", "blue_yellow")])
        return g[:, None] * Q, np.zeros(F), k, sum(len(v) for v in curve.values())
    if kind == "flat_dct":
        return rot(F, 2)[:, :n] @ Q, np.zeros(F), k, 0
    if kind == "random":
        return np.random.default_rng(3).standard_normal((F, n)) / np.sqrt(n), np.zeros(F), k, 0
    raise ValueError(kind)

import torch
DEV = "cuda" if torch.cuda.is_available() else "cpu"

def features(X, W, b, k, batch=32):
    """Pooled rectified responses: (pos, neg) x (whole, 4 quadrants) x (mean, max).
    Same arithmetic as a numpy loop; run with torch so it can use the GPU during a short session."""
    N, S = X.shape[0], X.shape[1]
    n = (S - k) // STRIDE + 1
    h = n // 2
    Wt = torch.tensor(W.T, dtype=torch.float32, device=DEV); bb = torch.tensor(b, dtype=torch.float32, device=DEV)
    out = np.zeros((N, W.shape[0] * 20), np.float32)
    regions = [(slice(0, n), slice(0, n)), (slice(0, h), slice(0, h)), (slice(0, h), slice(h, n)), (slice(h, n), slice(0, h)), (slice(h, n), slice(h, n))]
    for s in range(0, N, batch):
        x = torch.tensor(np.asarray(X[s:s + batch]), device=DEV).float().div(255).sub(0.5).permute(0, 3, 1, 2)
        P = torch.nn.functional.unfold(x, k, stride=STRIDE).transpose(1, 2)     # (b, n*n, 3kk), order (c, i, j)
        R = (P @ Wt + bb).reshape(len(x), n, n, -1)
        f = []
        for A in (R.clamp(min=0), (-R).clamp(min=0)):
            for a, c in regions:
                blk = A[:, a, c]
                f += [blk.mean((1, 2)), blk.amax((1, 2))]
        out[s:s + batch] = torch.cat(f, 1).sqrt().cpu().numpy()
    return out

def ridge_eval(Xtr, ytr, Xva, yva, ncls=10, lams=(0.003, 0.01, 0.03, 0.1, 0.3, 1, 3)):
    """Dual ridge on the CPU in float32, standardising in place to keep memory near 2 GB."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr -= mu; Xtr /= sd; Xva -= mu; Xva /= sd
    d = Xtr.shape[1]
    A = torch.from_numpy(Xtr); V = torch.from_numpy(Xva)
    if os.environ.get("KDEV") == "cuda":           # Gram matrices on the GPU (float32), the rest on the CPU
        Ag = A.cuda()
        K = torch.cat([(Ag[i:i + 2048] @ Ag.T).cpu() for i in range(0, len(Ag), 2048)])
        KV = torch.cat([(V[i:i + 2048].cuda() @ Ag.T).cpu() for i in range(0, len(V), 2048)])
        del Ag; torch.cuda.empty_cache()
    else:
        K = A @ A.T; KV = V @ A.T
    Y = torch.tensor(np.eye(ncls)[ytr] * 2 - 1, dtype=torch.float32)
    rng = np.random.default_rng(0); idx = rng.permutation(len(ytr)); cut = len(idx) // 5
    ho, tr = torch.tensor(idx[:cut]), torch.tensor(idx[cut:])
    def solver(Kt, Yt):
        e, U = torch.linalg.eigh(Kt.double() if os.environ.get("F64") else Kt); UY = U.T @ Yt.to(U.dtype)
        return lambda lam: U @ (UY / (e + lam * d)[:, None])
    sol = solver(K[tr][:, tr], Y[tr])
    yho = torch.tensor(ytr)[ho]
    acc = {l: float(((K[ho][:, tr] @ sol(l)).argmax(1) == yho).float().mean()) for l in lams}
    lam = max(acc, key=acc.get); del sol
    S = (KV @ solver(K, Y)(lam)).numpy()
    top1 = float((S.argmax(1) == yva).mean())
    top5 = float((np.argsort(-S, 1)[:, :5] == yva[:, None]).any(1).mean())
    return top1, top5, lam, S

if __name__ == "__main__":
    name = sys.argv[1]
    kinds = sys.argv[2].split(",")
    Xtr = np.load(f"{C}/train_160.npy", mmap_mode="r"); ytr = np.load(f"{C}/train_y.npy").astype(int)
    Xva = np.load(f"{C}/val_160.npy", mmap_mode="r"); yva = np.load(f"{C}/val_y.npy").astype(int)
    for kind in kinds:
        t0 = time.time()
        W, b, k, nbytes = make_bank(kind, name)
        fpath = f"/srv/ai/projects/nonneural-visual/banks/feat_{name}_{kind}.npz"
        if os.environ.get("PHASE") == "features":
            np.savez(fpath, tr=features(Xtr, W, b, k).astype(np.float16), va=features(Xva, W, b, k).astype(np.float16))
            print("features", kind, round(time.time() - t0), "s", flush=True); continue
        f = np.load(fpath); Ftr = f["tr"].astype(np.float32); Fva = f["va"].astype(np.float32); del f
        top1, top5, lam, S = ridge_eval(Ftr, ytr, Fva, yva)
        np.save(f"/srv/ai/projects/nonneural-visual/banks/scores_{name}_{kind}.npy", S.astype(np.float32))
        r = {"bank": name, "kind": kind, "stored_bytes": int(nbytes), "top1": round(top1, 4), "top5": round(top5, 4), "ridge": lam, "seconds": round(time.time() - t0)}
        print(json.dumps(r), flush=True)
        with open("/home/trevor/Projects/Research/nonneural-visual/understand/bank_results.jsonl", "a") as f:
            f.write(json.dumps(r) + "\n")
