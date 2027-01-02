"""Round 3 of the code-only audio decoder: richer explicit nonlinear features on the 3 causal latent frames
(squares, products of neighbouring frames, hinges of the newest frame), gated tables (k-means rule), and the cost of
storing the tables at 8, 6 and 4 bits. Scored on held-out clips against the real decoder's log-mel (dB RMS)."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from audio_decoder import load, feats, targets, untarget, ridge, melerr
D = "/srv/ai/projects/nonneural-visual/ltx25"; FLOOR = np.log(1e-5)
def build(lat, kind):
    X = feats(lat, [2, 1, 0]); z2, z1, z0 = X[..., :128], X[..., 128:256], X[..., 256:384]; one = X[..., -1:]
    parts = [z2, z1, z0]
    if "sq" in kind: parts += [z2 ** 2, z1 ** 2, z0 ** 2]
    if "prod" in kind: parts += [z0 * z1, z1 * z2]
    if "hinge" in kind: parts += [np.maximum(z0 - 1, 0), np.maximum(-z0 - 1, 0)]
    return np.concatenate(parts + [one], -1)
def quant(W, bits):
    q = 2 ** (bits - 1) - 1; s = np.abs(W).max(0, keepdims=True) / q
    return np.round(W / s).clip(-q, q) * s
def gated(Xtr, Ytr, Xv, K, lam, shrink, key):
    rng = np.random.default_rng(0); kc = key(Xtr); cen = kc[rng.choice(len(kc), K, replace=False)]
    for _ in range(30):
        a = ((kc[:, None] - cen[None]) ** 2).sum(-1).argmin(1)
        cen = np.stack([kc[a == k].mean(0) if (a == k).any() else cen[k] for k in range(K)])
    G = Xtr.T @ Xtr; Bv = Xtr.T @ Ytr; Ws = []
    for k in range(K):
        m = a == k; A_ = Xtr[m].T @ Xtr[m] + shrink * G; A_[np.diag_indices_from(A_)] += lam * np.trace(A_) / len(A_)
        Ws.append(np.linalg.solve(A_, Xtr[m].T @ Ytr[m] + shrink * Bv))
    av = ((key(Xv)[..., None, :] - cen) ** 2).sum(-1).argmin(-1)
    return Ws, av
if __name__ == "__main__":
    z, info, val = load(); tr = ~val
    lat, mel_dec = z["lat"].astype(np.float64), z["mel_dec"]; n, C, T, F = lat.shape; Y = targets(mel_dec, T); res = {}
    key = lambda X: X[..., 256:384]
    for kind in ["sq", "sq+prod", "sq+hinge", "sq+prod+hinge"]:
        X = build(lat, kind); Xtr = X[tr].reshape(-1, X.shape[-1]); Ytr = Y[tr].reshape(-1, Y.shape[-1])
        W = ridge(Xtr, Ytr, 1e-5); e1 = melerr(np.maximum(untarget(X[val] @ W, T), FLOOR), mel_dec[val])
        Ws, av = gated(Xtr, Ytr, X[val], 2, 1e-5, 0.05, key)
        Pv = np.zeros(X[val].shape[:2] + (Y.shape[-1],))
        for k in range(2): Pv[av == k] = X[val][av == k] @ Ws[k]
        e2 = melerr(np.maximum(untarget(Pv, T), FLOOR), mel_dec[val])
        q = {}
        for bits in (8, 6, 4):
            Pq = np.zeros_like(Pv)
            for k in range(2): Pq[av == k] = X[val][av == k] @ quant(Ws[k], bits)
            q[bits] = melerr(np.maximum(untarget(Pq, T), FLOOR), mel_dec[val])
        res[kind] = dict(single=e1, gated2=e2, gated2_bits=q, numbers=int(2 * W.size), bytes_at_6bit=int(2 * W.size * 6 // 8))
        print(kind, json.dumps(res[kind]), flush=True)
    json.dump(res, open(f"{D}/audio_decoder3.json", "w"), indent=1)
