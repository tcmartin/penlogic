"""Round 3 on video: more training data. The 24 decoded training clips (target: real 2.5 decoder) plus 72 clips
that were only encoded (target: the original video, which the real decoder reproduces at ~30 dB). Same tables as
round 1 (still, t0, t-1..1, gated), the in-sample ceiling, and LTX-2 tables on the same clips for comparison.
Scored on the 21 held-out clips against the real 2.5 decoder."""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from video_motion import *
t00 = time.time()
Z1 = np.load(f"{D}/v25_train_lat.npy").astype(np.float32); R1 = np.load(f"{D}/v25_train_rec.npy")
k = R1.reshape(len(R1), -1).any(1); Z1, R1 = Z1[k], R1[k]; ti = [i for i, kk in zip(json.load(open(f"{D}/v25_train_idx.json")), k) if kk]
mi = json.load(open(f"{D}/v25_more_idx.json")); Z2 = np.load(f"{D}/v25_more_lat.npy").astype(np.float32)
ok = np.abs(Z2).reshape(len(Z2), -1).sum(1) > 0; Z2 = Z2[ok]; mi = list(np.array(mi)[ok])
Vtr = np.load(f"{S}/train_vid.npy", mmap_mode="r"); R2 = np.asarray(Vtr[mi])
if os.path.exists(f"{D}/v25_new_lat.npy"):
    Z3 = np.load(f"{D}/v25_new_lat.npy").astype(np.float32); ok3 = np.abs(Z3).reshape(len(Z3), -1).sum(1) > 0
    Z2 = np.concatenate([Z2, Z3[ok3]]); R2 = np.concatenate([R2, np.load(f"{D}/v25_new_vid.npy")[ok3]])
OUT = os.environ.get("OUT", "video_motion3")
Ztr = np.concatenate([Z1, Z2]); Rtr = np.concatenate([R1, R2])
Zva = np.load(f"{D}/v25_val_lat.npy").astype(np.float32); Rva = np.load(f"{D}/v25_val_rec.npy")
vi = json.load(open(f"{D}/v25_val_idx.json")); kv = Rva.reshape(len(Rva), -1).any(1); Zva, Rva = Zva[kv], Rva[kv]; vi = list(np.array(vi)[kv])
info = json.load(open(f"{S}/clips.json")); names = np.array([info["val"][i][0] for i in vi])
res = {"n_train_decoded": len(Z1), "n_train_encoded_only": len(Z2), "n_val": len(Zva)}
def score(name, out, extra={}):
    o = tou8(out) if out.dtype != np.uint8 else out
    res[name] = dict(psnr=round(psnr(o, Rva), 2), motion_snr=round(motion_snr(o, Rva), 2),
                     by_video={s: round(psnr(o[names == s], Rva[names == s]), 2) for s in sorted(set(names))}, **extra)
    print(name, json.dumps(res[name]), f"{time.time()-t00:.0f}s", flush=True); json.dump(res, open(f"{D}/{OUT}.json", "w"), indent=1)
best = {}
for name, taps, still in [("still", [0], True), ("t0", [0], False), ("t-1..1", [-1, 0, 1], False)]:
    for lam in (1e-3, 1e-2):
        W0, _ = fit(Ztr, Rtr, taps, [0], lam=lam); W1, AB = fit(Ztr, Rtr, taps, [1, 2], still, lam=lam)
        score(f"{name}_lam{lam}", decode(Zva, W0, W1, taps, still), dict(numbers=int(W0.size + W1.size)))
        if name == "t-1..1" and lam == 1e-2: best = (W0, W1, AB)
W0, W1, (A, B) = best
def mcode(Z, t):
    T = Z.shape[2]; d = Z[:, :, min(t + 1, T - 1)] - Z[:, :, max(t - 1, 0)]; return d.transpose(0, 2, 3, 1)
M = np.concatenate([mcode(Ztr, t).reshape(-1, 128) for t in (1, 2)]); sc_ = M.std(0) + 1e-6; Mn = M / sc_
for K in (2, 4):
    rng = np.random.default_rng(0); cen = Mn[rng.choice(len(Mn), K, replace=False)]
    for _ in range(25):
        a = ((Mn[:, None] - cen[None]) ** 2).sum(-1).argmin(1)
        cen = np.stack([Mn[a == j].mean(0) if (a == j).any() else cen[j] for j in range(K)])
    sel = lambda Z, t, cen=cen: ((mcode(Z, t)[..., None, :] / sc_ - cen) ** 2).sum(-1).argmin(-1)
    for shrink in (0.1, 0.5):
        Ws = [fit(Ztr, Rtr, [-1, 0, 1], [1, 2], lam=1e-2, mask_fn=lambda Z, t, j=j: sel(Z, t) == j, shrink=(A, B, shrink))[0] for j in range(K)]
        score(f"gated_K{K}_shrink{shrink}", decode(Zva, W0, Ws, [-1, 0, 1], sel=sel), dict(cluster_sizes=np.bincount(a, minlength=K).tolist()))
# step-profile amplitude tables on the larger training set, with 1 and 3 temporal profiles (profiles from the decoded clips)
def dev(v):
    v = v.astype(np.float32) / 127.5 - 1
    return (v - blockmean_f(v))[:, 1:].reshape(len(v), 2, F, *v.shape[2:])
d = dev(R1); Mx = d.transpose(2, 0, 1, 3, 4, 5).reshape(F, -1); U = np.linalg.svd(Mx @ Mx.T)[0]; del d, Mx
def Xs(Z, t, taps, r):
    """temporal taps at the voxel plus a (2r+1)^2 spatial neighbourhood of the centre frame (edge padded)."""
    X = X_of(Z, t, taps)[..., :-1]
    if r:
        Zt = np.pad(Z[:, :, t], ((0, 0), (0, 0), (r, r), (r, r)), mode="edge"); h, w = Z.shape[3:]
        nb = [Zt[:, :, dy:dy + h, dx:dx + w] for dy in range(2 * r + 1) for dx in range(2 * r + 1) if (dy, dx) != (r, r)]
        X = np.concatenate([X, np.concatenate(nb, 1).transpose(0, 2, 3, 1)], -1)
    return np.concatenate([X, np.ones(X.shape[:-1] + (1,))], -1)
def blocks_t(R, t, kind, prof):
    v = R.astype(np.float32) / 127.5 - 1; fr = v[:, :1] if t == 0 else v[:, 1 + F * (t - 1):1 + F * t]
    y = fr.mean(1) if kind == "mean" else np.einsum("nj...,jk->nk...", fr - fr.mean(1, keepdims=True), prof).transpose(0, 2, 3, 4, 1)
    n, H, W = y.shape[:3]
    return y.reshape(n, H // P, P, W // P, P, -1).transpose(0, 1, 3, 2, 4, 5).reshape(n, H // P, W // P, -1)
def fitX(Z, R, ts, taps, r, kind, prof=None, lam=1e-2):
    A = 0; B = 0
    for t in ts:
        for i in range(0, len(Z), 8):
            x = Xs(Z[i:i + 8], t, taps, r).reshape(-1, Xs(Z[:1], t, taps, r).shape[-1]); y = blocks_t(R[i:i + 8], t, kind, prof).reshape(len(x), -1)
            A = A + x.T @ x; B = B + x.T @ y
    A[np.diag_indices_from(A)] += lam * np.trace(A) / len(A); return np.linalg.solve(A, B)
def unv(y, c):
    n = y.shape[0]; return y.reshape(n, 8, 8, P, P, c).transpose(0, 1, 3, 2, 4, 5).reshape(n, 256, 256, c)
for r in (0, 1):
    W0m = fitX(Ztr, Rtr, [0], [0], r, "mean"); W1m = fitX(Ztr, Rtr, [1, 2], [0], r, "mean")
    still = np.zeros((len(Zva), 17, 256, 256, 3), np.float32); still[:, 0] = unv(Xs(Zva, 0, [0], r) @ W0m, 3)
    for t in (1, 2): still[:, 1 + F * (t - 1):1 + F * t] = unv(Xs(Zva, t, [0], r) @ W1m, 3)[:, None]
    score(f"still_r{r}", still)
    for npf in (1, 3):
        prof = U[:, :npf]; Wa = fitX(Ztr, Rtr, [1, 2], [-1, 0, 1], r, "amp", prof)
        out = still.copy()
        for t in (1, 2):
            a = unv(Xs(Zva, t, [-1, 0, 1], r) @ Wa, 3 * npf).reshape(len(Zva), 256, 256, 3, npf)
            out[:, 1 + F * (t - 1):1 + F * t] += np.einsum("nhwck,jk->njhwc", a, prof)
        score(f"still_r{r}+steps{npf}_taps3_r{r}", out, dict(numbers=int(W1m.size + Wa.size)))
# in-sample ceiling for 't-1..1'
Zall = np.concatenate([Ztr, Zva]); Rall = np.concatenate([Rtr, Rva])
W0a, _ = fit(Zall, Rall, [-1, 0, 1], [0]); W1a, _ = fit(Zall, Rall, [-1, 0, 1], [1, 2]); score("t-1..1_in_sample_ceiling", decode(Zva, W0a, W1a, [-1, 0, 1])); del Zall, Rall
# LTX-2 on the same clips (its latents, its real decoder; training on the same 96 clips with its own decoder outputs)
tall = ti + mi  # LTX-2 latents exist only for the original training clips
Z2tr = np.load(f"{S}/train_lat.npy", mmap_mode="r")[tall].astype(np.float32); R2tr = np.load(f"{S}/train_rec.npy", mmap_mode="r")[tall]
Z2va = np.load(f"{S}/val_lat.npy", mmap_mode="r")[vi].astype(np.float32); R2va = np.load(f"{S}/val_rec.npy", mmap_mode="r")[vi]
for name, taps, still in [("still", [0], True), ("t0", [0], False), ("t-1..1", [-1, 0, 1], False)]:
    W0, _ = fit(Z2tr, R2tr, taps, [0], lam=1e-2); W1, _ = fit(Z2tr, R2tr, taps, [1, 2], still, lam=1e-2)
    o = tou8(decode(Z2va, W0, W1, taps, still)); res[f"ltx2_{name}"] = dict(psnr=round(psnr(o, R2va), 2), motion_snr=round(motion_snr(o, R2va), 2))
    print(f"ltx2_{name}", res[f"ltx2_{name}"], flush=True); json.dump(res, open(f"{D}/{OUT}.json", "w"), indent=1)
print("MOTION3_DONE")
