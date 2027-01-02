"""Can a code-only decoder for the LTX-2.5 video latent capture motion?  Scored against the real 2.5 decoder on
held-out clips (cat video, home recording, screen capture; 17 frames, 256 px).
Each latent voxel (128 numbers) covers 8 frames x 32 x 32 px (the first latent frame covers 1 frame).
  still     : linear table, voxel -> one still 32x32 patch repeated over its 8 frames
  t0        : linear table, voxel -> its 8-frame block (as the LTX-2 study did)
  t-1..1    : the same block from the voxel and its two time neighbours (cross-fades possible)
  gated K   : K 't-1..1' tables chosen per voxel by a code rule (k-means on the latent's time difference)
  warp      : explicit motion: estimate a displacement field between neighbouring decoded key images by
              block matching (code), then slide the key image along it inside the 8 frames; plus the linear detail
Oracles from the real decoder's own frames show how much motion there is and how much pure translation explains.
Metrics: PSNR (dB) of the whole clip, and 'motion SNR': how much of each block's change around its own mean
(the part a still decoder misses) is reproduced (0 dB = none, higher is better)."""
import sys, os, json, time, numpy as np
D = "/srv/ai/projects/nonneural-visual/ltx25"; S = "/srv/ai/projects/nonneural-visual/vae_ltx2"
F, P = 8, 32

def psnr(a, b):
    m = ((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean(); return 10 * np.log10(255 ** 2 / m)

def blockmean(v):
    """(n,17,H,W,3) -> same shape, each latent frame's frames replaced by their mean (frame 0 alone)."""
    v = v.astype(np.float32); o = v.copy()
    for t in (1, 2):
        s = slice(1 + F * (t - 1), 1 + F * t); o[:, s] = v[:, s].mean(1, keepdims=True)
    return o

def motion_snr(pred, real):
    p, r = pred.astype(np.float32), real.astype(np.float32)
    dp, dr = (p - blockmean(p))[:, 1:], (r - blockmean(r))[:, 1:]
    return float(10 * np.log10((dr ** 2).sum() / ((dr - dp) ** 2).sum()))

def X_of(Z, t, taps):
    n, C, T, h, w = Z.shape
    cols = [Z[:, :, min(max(t + d, 0), T - 1)] for d in taps]
    X = np.concatenate(cols, 1).transpose(0, 2, 3, 1)
    return np.concatenate([X, np.ones(X.shape[:-1] + (1,), X.dtype)], -1).astype(np.float64)

def Y_of(V, t, still=False):
    fr = V[:, :1] if t == 0 else V[:, 1 + F * (t - 1):1 + F * t]
    fr = fr.astype(np.float32) / 127.5 - 1
    if still: fr = fr.mean(1, keepdims=True)
    n, f, H, W, _ = fr.shape
    return fr.reshape(n, f, H // P, P, W // P, P, 3).transpose(0, 2, 4, 1, 3, 5, 6).reshape(n, H // P, W // P, -1)

def unY(y, f, H, W):
    n = y.shape[0]
    v = y.reshape(n, H // P, W // P, f, P, P, 3).transpose(0, 3, 1, 4, 2, 5, 6).reshape(n, f, H, W, 3)
    return v

def tou8(v): return ((v + 1) * 127.5).clip(0, 255).round().astype(np.uint8)

def fit(Z, R, taps, ts, still=False, lam=1e-3, mask_fn=None, shrink=None):
    A = 0; B = 0
    for t in ts:
        for i in range(0, len(Z), 8):
            x = X_of(Z[i:i + 8], t, taps); y = Y_of(R[i:i + 8], t, still).astype(np.float64)
            if mask_fn is not None:
                m = mask_fn(Z[i:i + 8], t); x, y = x[m], y[m]
                if len(x) == 0: continue
            x = x.reshape(-1, x.shape[-1]); y = y.reshape(len(x), -1)
            A = A + x.T @ x; B = B + x.T @ y
    if shrink is not None:
        A = A + shrink[2] * shrink[0]; B = B + shrink[2] * shrink[1]
    A2 = A.copy(); A2[np.diag_indices_from(A2)] += lam * np.trace(A2) / len(A2)
    return np.linalg.solve(A2, B).astype(np.float32), (A, B)

def decode(Z, W0, W1, taps, still=False, H=256, Wd=256, sel=None):
    out = [unY(X_of(Z, 0, taps) @ W0, 1, H, Wd)]
    for t in range(1, Z.shape[2]):
        if sel is None: y = X_of(Z, t, taps) @ W1
        else:
            x = X_of(Z, t, taps); k = sel(Z, t); y = np.zeros(x.shape[:-1] + (W1[0].shape[1],), np.float32)
            for j, Wk in enumerate(W1): y[k == j] = x[k == j] @ Wk
        y = unY(y, 1 if still else F, H, Wd)
        out.append(np.repeat(y, F, 1) if still else y)
    return np.concatenate(out, 1)

# ---------------- explicit motion: block matching and warping (numpy only) ----------------
def gray(v): return v[..., 0] * 0.299 + v[..., 1] * 0.587 + v[..., 2] * 0.114

def block_flow(a, b, bs=16, rad=10):
    """displacement (dy, dx) per bs x bs block that best maps image a onto image b (b(x) ~ a(x - d)). a, b: (H, W)."""
    H, W = a.shape; pa = np.pad(a, rad, mode="edge")
    best = np.full((H // bs, W // bs), np.inf); fl = np.zeros((H // bs, W // bs, 2))
    for dy in range(-rad, rad + 1):
        for dx in range(-rad, rad + 1):
            sh = pa[rad - dy:rad - dy + H, rad - dx:rad - dx + W]      # a shifted by +d
            e = ((sh - b) ** 2).reshape(H // bs, bs, W // bs, bs).mean((1, 3)) + 1e-4 * (dy * dy + dx * dx)
            m = e < best; best[m] = e[m]; fl[m] = (dy, dx)
    return fl

def upflow(fl, H, W):
    """block flow -> smooth per-pixel flow by bilinear interpolation of block centres."""
    gh, gw = fl.shape[:2]; ys = (np.arange(H) + 0.5) / (H / gh) - 0.5; xs = (np.arange(W) + 0.5) / (W / gw) - 0.5
    y0 = np.clip(np.floor(ys).astype(int), 0, gh - 1); y1 = np.clip(y0 + 1, 0, gh - 1); wy = np.clip(ys - y0, 0, 1)
    x0 = np.clip(np.floor(xs).astype(int), 0, gw - 1); x1 = np.clip(x0 + 1, 0, gw - 1); wx = np.clip(xs - x0, 0, 1)
    f = fl[y0][:, x0] * (1 - wy)[:, None, None] * (1 - wx)[None, :, None] + fl[y1][:, x0] * wy[:, None, None] * (1 - wx)[None, :, None] \
        + fl[y0][:, x1] * (1 - wy)[:, None, None] * wx[None, :, None] + fl[y1][:, x1] * wy[:, None, None] * wx[None, :, None]
    return f

def warp(img, flow, s):
    """sample img at x - s*flow (bilinear). img (H,W,3), flow (H,W,2)."""
    H, W = img.shape[:2]; yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    sy = np.clip(yy - s * flow[..., 0], 0, H - 1); sx = np.clip(xx - s * flow[..., 1], 0, W - 1)
    y0 = np.floor(sy).astype(int); x0 = np.floor(sx).astype(int); y1 = np.minimum(y0 + 1, H - 1); x1 = np.minimum(x0 + 1, W - 1)
    wy = (sy - y0)[..., None]; wx = (sx - x0)[..., None]
    return img[y0, x0] * (1 - wy) * (1 - wx) + img[y1, x0] * wy * (1 - wx) + img[y0, x1] * (1 - wy) * wx + img[y1, x1] * wy * wx

def warp_decode(keys, detail=None, beta=1.0):
    """keys: (n, 3, H, W, 3) key images in [-1,1] for latent frames 0,1,2 (frame 0 = first frame, 1,2 = block means).
    Inside block t, frame j sits (j - 3.5) frames from the block centre; centres are 8 frames apart (frame 0 is 4.5
    frames before block 1's centre). Flow per 8 frames is taken between neighbouring key images."""
    n = keys.shape[0]; out = np.zeros((n, 17) + keys.shape[2:], np.float32)
    for i in range(n):
        g = [gray(keys[i, t]) for t in range(3)]
        f12 = upflow(block_flow(g[1], g[2]), *g[1].shape)
        out[i, 0] = keys[i, 0]
        for t, fl in ((1, f12), (2, f12)):
            for j in range(F):
                out[i, 1 + F * (t - 1) + j] = warp(keys[i, t], fl, (j - 3.5) / F)
    if detail is not None:
        out = out + beta * (detail - blockmean_f(detail))
    return out

def blockmean_f(v):
    o = v.copy()
    for t in (1, 2):
        s = slice(1 + F * (t - 1), 1 + F * t); o[:, s] = v[:, s].mean(1, keepdims=True)
    return o

def keys_of(v):
    """(n,17,H,W,3) float -> (n,3,H,W,3): frame 0, block-1 mean, block-2 mean."""
    return np.stack([v[:, 0], v[:, 1:9].mean(1), v[:, 9:17].mean(1)], 1)

if __name__ == "__main__":
    t00 = time.time()
    Ztr = np.load(f"{D}/v25_train_lat.npy").astype(np.float32); Rtr = np.load(f"{D}/v25_train_rec.npy")
    Zva = np.load(f"{D}/v25_val_lat.npy").astype(np.float32); Rva = np.load(f"{D}/v25_val_rec.npy")
    vi = json.load(open(f"{D}/v25_val_idx.json")); Vva = np.load(f"{S}/val_vid.npy", mmap_mode="r")[vi]
    info = json.load(open(f"{S}/clips.json")); names = [info["val"][i][0] for i in vi]
    keep = Rtr.reshape(len(Rtr), -1).any(1); Ztr, Rtr = Ztr[keep], Rtr[keep]
    kv = Rva.reshape(len(Rva), -1).any(1); Zva, Rva, Vva = Zva[kv], Rva[kv], Vva[kv]; vi = list(np.array(vi)[kv]); names = [info["val"][i][0] for i in vi]
    res = {"n_train": len(Ztr), "n_val": len(Zva), "real_25_vs_original_dB": psnr(Rva, Vva)}
    def score(name, out, extra={}):
        o = tou8(out) if out.dtype != np.uint8 else out
        row = dict(psnr=round(psnr(o, Rva), 2), motion_snr=round(motion_snr(o, Rva), 2),
                   by_video={s: round(psnr(o[np.array(names) == s], Rva[np.array(names) == s]), 2) for s in sorted(set(names))}, **extra)
        res[name] = row; print(name, json.dumps(row), f"{time.time()-t00:.0f}s", flush=True)
        json.dump(res, open(f"{D}/video_motion.json", "w"), indent=1)
    # oracles from the real decoder's own frames
    Rf = Rva.astype(np.float32) / 127.5 - 1
    score("oracle_still_blockmean", tou8(blockmean_f(Rf)))
    score("oracle_warp_of_real_keys", tou8(warp_decode(keys_of(Rf))))
    # linear tables
    tabs = {}
    for name, taps, still in [("still", [0], True), ("t0", [0], False), ("t-1..1", [-1, 0, 1], False)]:
        W0, _ = fit(Ztr, Rtr, taps, [0]); W1, AB = fit(Ztr, Rtr, taps, [1, 2], still)
        out = decode(Zva, W0, W1, taps, still); tabs[name] = (W0, W1, AB, out)
        score(name, out, dict(numbers=int(W0.size + W1.size)))
    # explicit motion on top of the table: key images from the 't-1..1' table, warped; plus its own detail
    lin = tabs["t-1..1"][3]
    wk = warp_decode(keys_of(lin))
    score("warp_on_table_keys", wk)
    score("warp_plus_table_detail", wk + (lin - blockmean_f(lin)))
    # gated tables: code rule = k-means cluster of the latent's time difference at that voxel
    W0, W1s, (A, B), _ = tabs["t-1..1"]
    def mcode(Z, t):
        T = Z.shape[2]; d = Z[:, :, min(t + 1, T - 1)] - Z[:, :, max(t - 1, 0)]
        return d.transpose(0, 2, 3, 1)
    for K in (2, 4, 8):
        rng = np.random.default_rng(0)
        M = np.concatenate([mcode(Ztr, t).reshape(-1, 128) for t in (1, 2)])
        sc = M.std(0) + 1e-6; Mn = M / sc; cen = Mn[rng.choice(len(Mn), K, replace=False)]
        for _ in range(25):
            a = ((Mn[:, None] - cen[None]) ** 2).sum(-1).argmin(1)
            cen = np.stack([Mn[a == k].mean(0) if (a == k).any() else cen[k] for k in range(K)])
        sel = lambda Z, t: ((mcode(Z, t)[..., None, :] / sc - cen) ** 2).sum(-1).argmin(-1)
        Ws = [fit(Ztr, Rtr, [-1, 0, 1], [1, 2], mask_fn=lambda Z, t, k=k: sel(Z, t) == k, shrink=(A, B, 0.05))[0] for k in range(K)]
        out = decode(Zva, W0, Ws, [-1, 0, 1], sel=sel)
        score(f"gated_K{K}", out, dict(numbers=int(W0.size + sum(w.size for w in Ws)), cluster_sizes=np.bincount(a, minlength=K).tolist()))
    # ceiling for a linear 't-1..1' table: fitted on training + held-out clips together (optimistic, in-sample)
    Zall = np.concatenate([Ztr, Zva]); Rall = np.concatenate([Rtr, Rva])
    W0a, _ = fit(Zall, Rall, [-1, 0, 1], [0]); W1a, _ = fit(Zall, Rall, [-1, 0, 1], [1, 2])
    score("t-1..1_in_sample_ceiling", decode(Zva, W0a, W1a, [-1, 0, 1]))
    del Zall, Rall
    # the same tables for LTX-2 on the same clips (its latents and its real decoder's outputs), for a fair comparison
    ti = json.load(open(f"{D}/v25_train_idx.json")); ti = [i for i, k in zip(ti, keep) if k]
    Z2tr = np.load(f"{S}/train_lat.npy", mmap_mode="r")[ti].astype(np.float32); R2tr = np.load(f"{S}/train_rec.npy", mmap_mode="r")[ti]
    Z2va = np.load(f"{S}/val_lat.npy", mmap_mode="r")[vi].astype(np.float32); R2va = np.load(f"{S}/val_rec.npy", mmap_mode="r")[vi]
    res["ltx2_real_vs_original_dB"] = psnr(R2va, Vva)
    for name, taps, still in [("still", [0], True), ("t0", [0], False), ("t-1..1", [-1, 0, 1], False)]:
        W0, _ = fit(Z2tr, R2tr, taps, [0]); W1, _ = fit(Z2tr, R2tr, taps, [1, 2], still)
        o = tou8(decode(Z2va, W0, W1, taps, still))
        res[f"ltx2_{name}"] = dict(psnr=round(psnr(o, R2va), 2), motion_snr=round(motion_snr(o, R2va), 2))
        print(f"ltx2_{name}", res[f"ltx2_{name}"], flush=True)
    json.dump(res, open(f"{D}/video_motion.json", "w"), indent=1)
    print("VIDEO_MOTION_DONE")
