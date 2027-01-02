"""Stage 3 test: nearest-neighbour residual correction for the code-only audio decoder. After stage 1 (codec r6),
each latent frame's residual block (real decoder minus stage 1: 4 mel frames x 64 bands) is stored with its key, the
three newest latent frames (384 numbers, standardised). A held-out frame gets stage 1 plus a shrunken mean of its k
nearest stored residuals. Pool clips (dev split every 5th) choose k and the shrink; held-out clips are scored once."""
import sys, os, glob, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from audio_codec import AudioCodec, FLOOR, features
from audio_decoder import load, melerr, targets, untarget
D = "/srv/ai/projects/nonneural-visual/ltx25"
c = AudioCodec.load(f"{D}/audio_codec_r6.npz")
z, info, val = load(); mores = [np.load(p) for p in sorted(glob.glob(f"{D}/audio_more*.npz"))]
lat = np.concatenate([z["lat"][~val]] + [m["lat"] for m in mores]); mel = np.concatenate([z["mel_dec"][~val]] + [m["mel_dec"] for m in mores])
latv, melv = z["lat"][val], z["mel_dec"][val]; T = lat.shape[2]
def stage1(L): return np.stack([c.decode(l) for l in L])
def key(L): return features(L.astype(np.float64), "")[..., :384].reshape(-1, 384)
S1, S1v = stage1(lat), stage1(latv)
R = (targets(mel, T) - targets(S1, T)).reshape(-1, 512)          # residual per latent frame
K, Kv = key(lat), key(latv); mu, sd = K.mean(0), K.std(0) + 1e-6; K = ((K - mu) / sd).astype(np.float32); Kv = ((Kv - mu) / sd).astype(np.float32)
dv = np.repeat(np.arange(len(lat)) % 5 == 0, T)
def correct(Kq, Kref, Rref, k, a):
    out = np.zeros((len(Kq), 512))
    for s in range(0, len(Kq), 1024):
        d = (Kq[s:s + 1024] ** 2).sum(1)[:, None] - 2 * Kq[s:s + 1024] @ Kref.T + (Kref ** 2).sum(1)[None]
        idx = np.argpartition(d, k, axis=1)[:, :k]; out[s:s + 1024] = a * Rref[idx].mean(1)
    return out
best = (1e9, None)
for k in (4, 16, 64):
    corr = correct(K[dv], K[~dv], R[~dv], k, 1.0)
    for a in (0.25, 0.5, 1.0):
        P = np.maximum(untarget(targets(S1, T).reshape(-1, 512)[dv].reshape(-1, T, 512) + a * corr.reshape(-1, T, 512), T), FLOOR)
        e = melerr(P, mel[np.arange(len(lat)) % 5 == 0]); print("k", k, "shrink", a, "dev", round(e, 4), flush=True)
        if e < best[0]: best = (e, (k, a))
dev_base = melerr(S1[np.arange(len(lat)) % 5 == 0], mel[np.arange(len(lat)) % 5 == 0])
k, a = best[1]; corr = correct(Kv, K, R, k, a)
Pv = np.maximum(untarget(targets(S1v, T) + corr.reshape(len(latv), T, 512), T), FLOOR)
res = dict(dev_stage1=dev_base, dev_best=best[0], k=k, shrink=a, heldout_stage1=melerr(S1v, melv), heldout_knn=melerr(Pv, melv), stored_numbers=int(K.size + R.size))
json.dump(res, open(f"{D}/audio_knn.json", "w"), indent=1); print(json.dumps(res))
