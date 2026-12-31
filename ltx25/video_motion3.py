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
Ztr = np.concatenate([Z1, Z2]); Rtr = np.concatenate([R1, R2])
Zva = np.load(f"{D}/v25_val_lat.npy").astype(np.float32); Rva = np.load(f"{D}/v25_val_rec.npy")
vi = json.load(open(f"{D}/v25_val_idx.json")); kv = Rva.reshape(len(Rva), -1).any(1); Zva, Rva = Zva[kv], Rva[kv]; vi = list(np.array(vi)[kv])
info = json.load(open(f"{S}/clips.json")); names = np.array([info["val"][i][0] for i in vi])
res = {"n_train_decoded": len(Z1), "n_train_encoded_only": len(Z2), "n_val": len(Zva)}
def score(name, out, extra={}):
    o = tou8(out) if out.dtype != np.uint8 else out
    res[name] = dict(psnr=round(psnr(o, Rva), 2), motion_snr=round(motion_snr(o, Rva), 2),
                     by_video={s: round(psnr(o[names == s], Rva[names == s]), 2) for s in sorted(set(names))}, **extra)
    print(name, json.dumps(res[name]), f"{time.time()-t00:.0f}s", flush=True); json.dump(res, open(f"{D}/video_motion3.json", "w"), indent=1)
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
# in-sample ceiling for 't-1..1'
Zall = np.concatenate([Ztr, Zva]); Rall = np.concatenate([Rtr, Rva])
W0a, _ = fit(Zall, Rall, [-1, 0, 1], [0]); W1a, _ = fit(Zall, Rall, [-1, 0, 1], [1, 2]); score("t-1..1_in_sample_ceiling", decode(Zva, W0a, W1a, [-1, 0, 1])); del Zall, Rall
# LTX-2 on the same clips (its latents, its real decoder; training on the same 96 clips with its own decoder outputs)
tall = ti + mi
Z2tr = np.load(f"{S}/train_lat.npy", mmap_mode="r")[tall].astype(np.float32); R2tr = np.load(f"{S}/train_rec.npy", mmap_mode="r")[tall]
Z2va = np.load(f"{S}/val_lat.npy", mmap_mode="r")[vi].astype(np.float32); R2va = np.load(f"{S}/val_rec.npy", mmap_mode="r")[vi]
for name, taps, still in [("still", [0], True), ("t0", [0], False), ("t-1..1", [-1, 0, 1], False)]:
    W0, _ = fit(Z2tr, R2tr, taps, [0], lam=1e-2); W1, _ = fit(Z2tr, R2tr, taps, [1, 2], still, lam=1e-2)
    o = tou8(decode(Z2va, W0, W1, taps, still)); res[f"ltx2_{name}"] = dict(psnr=round(psnr(o, R2va), 2), motion_snr=round(motion_snr(o, R2va), 2))
    print(f"ltx2_{name}", res[f"ltx2_{name}"], flush=True); json.dump(res, open(f"{D}/video_motion3.json", "w"), indent=1)
print("MOTION3_DONE")
