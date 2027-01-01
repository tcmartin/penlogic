"""Round 6 of the audio decoder's self-training: the same greedy heuristic search as audio_learn.py, but every fit is
accumulated on the GPU in small chunks (our own arithmetic, under 300 MB), so a wider search fits in the time.
Pool: audio_ref training clips + all audio_more*.npz clips (246). Dev split: every 5th pool clip. Held-out: the 13
audio_ref clips, scored once at the end. Candidates per round: add or drop a feature group, K in 1..8, ridge strength,
shrinkage of the gated tables toward the shared one."""
import sys, os, glob, json, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from audio_codec import features, GROUPS, FLOOR
from audio_decoder import load, targets, untarget, melerr
D = "/srv/ai/projects/nonneural-visual/ltx25"; dev_ = torch.device("cuda"); dt = torch.float64
z, info, val = load(); mores = [np.load(p) for p in sorted(glob.glob(f"{D}/audio_more*.npz"))]
lat = np.concatenate([z["lat"][~val]] + [m["lat"] for m in mores]).astype(np.float64)
mel = np.concatenate([z["mel_dec"][~val]] + [m["mel_dec"] for m in mores]); latv, melv = z["lat"][val].astype(np.float64), z["mel_dec"][val]
T = lat.shape[2]; Y = targets(mel, T); dv = np.arange(len(lat)) % 5 == 0; ft = ~dv
print("pool", len(lat), flush=True)
CH = 12
def chunks(idx):
    for a in range(0, len(idx), CH): yield idx[a:a + CH]
def kmeans(kind, idx, K, seed=0):
    Zs = torch.cat([torch.from_numpy(features(lat[c], kind)[..., 256:384].reshape(-1, 128)) for c in chunks(idx)]).to(dev_, dt)
    g = torch.Generator().manual_seed(seed); cen = Zs[torch.randperm(len(Zs), generator=g)[:K].to(dev_)]
    for _ in range(30):
        a = torch.cdist(Zs, cen).argmin(1)
        cen = torch.stack([Zs[a == k].mean(0) if (a == k).any() else cen[k] for k in range(K)])
    return cen
def train(kind, idx, K, lam, shrink):
    cen = kmeans(kind, idx, K) if K > 1 else None; G = B = None
    for c in chunks(idx):
        F_ = features(lat[c], kind); X = torch.from_numpy(F_.reshape(-1, F_.shape[-1])).to(dev_, dt)
        Yc = torch.from_numpy(Y[c].reshape(len(X), -1)).to(dev_, dt)
        a = torch.cdist(X[:, 256:384], cen).argmin(1) if K > 1 else torch.zeros(len(X), dtype=torch.long, device=dev_)
        if G is None: n = X.shape[1]; G = torch.zeros(K, n, n, device=dev_, dtype=dt); B = torch.zeros(K, n, Yc.shape[1], device=dev_, dtype=dt)
        for k in range(K):
            m = a == k; G[k] += X[m].T @ X[m]; B[k] += X[m].T @ Yc[m]
    Gs, Bs = G.sum(0), B.sum(0); Ws = []
    for k in range(K):
        A = G[k] + (shrink * Gs if K > 1 else 0); A = A + lam * torch.trace(A) / len(A) * torch.eye(len(A), device=dev_, dtype=dt)
        Ws.append(torch.linalg.solve(A, B[k] + (shrink * Bs if K > 1 else 0)))
    return cen, Ws
def predict(kind, L, cen, Ws):
    X = torch.from_numpy(features(L, kind)).to(dev_, dt); sh = X.shape
    X = X.reshape(-1, sh[-1]); a = torch.cdist(X[:, 256:384], cen).argmin(1) if cen is not None else torch.zeros(len(X), dtype=torch.long, device=dev_)
    P = torch.zeros(len(X), Ws[0].shape[1], device=dev_, dtype=dt)
    for k, W in enumerate(Ws): P[a == k] = X[a == k] @ W
    return np.maximum(untarget(P.reshape(sh[0], sh[1], -1).cpu().numpy(), T), FLOOR)
def score(r):
    cen, Ws = train(r["kind"], np.where(ft)[0], r["K"], r["lam"], r["shrink"])
    return melerr(np.concatenate([predict(r["kind"], lat[c], cen, Ws) for c in chunks(np.where(dv)[0])]), mel[dv])
r = dict(kind=os.environ.get("START", "hinge+prod+sq+tap3"), K=2, lam=1e-5, shrink=0.05); best = score(r); log = [dict(r, dev=best)]; print("start", r, round(best, 4), flush=True)
for rnd in range(10):
    have = set(r["kind"].split("+")); cands = [dict(r, kind="+".join(sorted(have | {g}))) for g in GROUPS if g not in have]
    cands += [dict(r, kind="+".join(sorted(have - {g}))) for g in have]
    cands += [dict(r, K=k) for k in (1, 2, 3, 4, 6) if k != r["K"]] + [dict(r, lam=l) for l in (1e-7, 1e-6, 1e-5, 1e-4) if l != r["lam"]]
    cands += [dict(r, shrink=s) for s in (0.01, 0.05, 0.2, 0.5) if s != r["shrink"]]
    nfeat = lambda c: features(lat[:1, :, :8], c["kind"]).shape[-1]
    cands = [c for c in cands if c["K"] * nfeat(c) ** 2 * 8 < 8e7]
    res = []
    for c in cands:
        t = time.time(); e = score(c); res.append((e, c)); print(f"  round {rnd} {c} dev {e:.4f} ({time.time()-t:.0f}s)", flush=True)
    e, c = min(res, key=lambda x: x[0])
    if e < best * 0.997: r, best = c, e; log.append(dict(r, dev=best)); print("KEEP", r, round(best, 4), flush=True)
    else: print("stop"); break
cen, Ws = train(r["kind"], np.arange(len(lat)), r["K"], r["lam"], r["shrink"])
e = melerr(predict(r["kind"], latv, cen, Ws), melv)
out = dict(search=log, final=dict(r, heldout_dB=e, numbers=int(sum(W.numel() for W in Ws))))
np.savez(f"{D}/audio_codec_{os.environ.get('TAG', 'r6')}.npz", cen=(cen.cpu().numpy().astype(np.float32) if cen is not None else np.zeros((1, 128), np.float32)), kind=r["kind"],
         **{f"q{k}": W.cpu().numpy().astype(np.float16) for k, W in enumerate(Ws)}, **{f"s{k}": np.ones((1, W.shape[1]), np.float32) for k, W in enumerate(Ws)})
json.dump(out, open(f"{D}/audio_learn_gpu_{os.environ.get('TAG', 'r6')}.json", "w"), indent=1); print(json.dumps(out["final"]))
