"""Self-training loop for the code-only audio decoder (round 4). Pool = audio_ref training clips + audio_more clips.
A dev split (every 5th pool clip) steers a greedy heuristic search: each round tries adding one feature group,
changing the number of gated tables K or the ridge strength, keeps the change only if dev error drops by > 0.5%,
and stops when nothing helps. The chosen recipe is refitted on the whole pool and scored once on the held-out clips.
Writes $D/audio_learn.json and the final codec $D/audio_codec.npz (float16 tables)."""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from audio_codec import features, GROUPS, AudioCodec, FLOOR
from audio_decoder import load, targets, untarget, melerr
D = "/srv/ai/projects/nonneural-visual/ltx25"
import glob
z, info, val = load(); mores = [np.load(p) for p in sorted(glob.glob(f"{D}/audio_more*.npz"))]
more = {k: np.concatenate([m[k] for m in mores]) for k in ("lat", "mel_dec")}
lat = np.concatenate([z["lat"][~val], more["lat"]]).astype(np.float64); mel = np.concatenate([z["mel_dec"][~val], more["mel_dec"]])
latv, melv = z["lat"][val].astype(np.float64), z["mel_dec"][val]
T = lat.shape[2]; Y = targets(mel, T); dev = np.arange(len(lat)) % 5 == 0; fit = ~dev
print("pool", len(lat), "fit", fit.sum(), "dev", dev.sum(), "held-out", len(latv), flush=True)

def train(Xf, Yf, K, lam, shrink=0.05, seed=0):
    Xf = Xf.reshape(-1, Xf.shape[-1]); Yf = Yf.reshape(-1, Yf.shape[-1])
    G = Xf.T @ Xf; B = Xf.T @ Yf
    if K == 1:
        A = G.copy(); A[np.diag_indices_from(A)] += lam * np.trace(A) / len(A); return np.zeros((1, 128)), [np.linalg.solve(A, B)]
    kc = Xf[:, 256:384]; rng = np.random.default_rng(seed); cen = kc[rng.choice(len(kc), K, replace=False)]
    for _ in range(30):
        a = ((kc[:, None] - cen[None]) ** 2).sum(-1).argmin(1)
        cen = np.stack([kc[a == k].mean(0) if (a == k).any() else cen[k] for k in range(K)])
    Ws = []
    for k in range(K):
        m = a == k; A = Xf[m].T @ Xf[m] + shrink * G; A[np.diag_indices_from(A)] += lam * np.trace(A) / len(A)
        Ws.append(np.linalg.solve(A, Xf[m].T @ Yf[m] + shrink * B))
    return cen, Ws

def predict(X, cen, Ws):
    k = ((X[..., 256:384][..., None, :] - cen) ** 2).sum(-1).argmin(-1)
    P = np.zeros(X.shape[:-1] + (Ws[0].shape[1],))
    for j, W in enumerate(Ws): P[k == j] = X[k == j] @ W
    return np.maximum(untarget(P, T), FLOOR)

def score(recipe):
    X = features(lat, recipe["kind"]); cen, Ws = train(X[fit], Y[fit], recipe["K"], recipe["lam"])
    return melerr(predict(X[dev], cen, Ws), mel[dev])

recipe = json.load(open(f"{D}/audio_learn.json"))["final"] if os.path.exists(f"{D}/audio_learn.json") and os.environ.get("RESUME") else dict(kind="sq", K=2, lam=1e-5)
recipe = {k: recipe[k] for k in ("kind", "K", "lam")}; best = score(recipe); log = [dict(recipe, dev=best)]
print("start", recipe, round(best, 3), flush=True)
for rnd in range(int(os.environ.get("ROUNDS", 8))):
    cands = []
    have = set(recipe["kind"].split("+"))
    cands += [dict(recipe, kind="+".join(sorted(have | {g}))) for g in GROUPS if g not in have]
    cands += [dict(recipe, kind="+".join(sorted(have - {g}))) for g in have]
    cands += [dict(recipe, K=k) for k in (1, 2, 3, 4, 6) if k != recipe["K"]]
    cands += [dict(recipe, lam=l) for l in (1e-6, 1e-5, 1e-4, 1e-3) if l != recipe["lam"]]
    res = []
    for c in cands:
        t = time.time(); e = score(c); res.append((e, c)); print(f"  round {rnd} try {c} dev {e:.3f} ({time.time()-t:.0f}s)", flush=True)
    e, c = min(res, key=lambda r: r[0])
    if e < best * 0.995:
        recipe, best = c, e; log.append(dict(recipe, dev=best)); print("KEEP", recipe, round(best, 3), flush=True)
    else:
        print("no improvement; stop", flush=True); break
# final: refit on the whole pool, score once on held-out clips; also the round-2 recipe on the whole pool for comparison
out = {"search": log, "pool_clips": int(len(lat))}
for name, rc in [("final", recipe), ("round2_recipe_more_data", dict(kind="sq", K=2, lam=1e-5))]:
    X = features(lat, rc["kind"]); cen, Ws = train(X, Y, rc["K"], rc["lam"])
    out[name] = dict(rc, heldout_dB=melerr(predict(features(latv, rc["kind"]), cen, Ws), melv), numbers=int(sum(w.size for w in Ws)))
    print(name, out[name], flush=True)
    if name == "final":
        np.savez(f"{D}/audio_codec.npz", cen=cen.astype(np.float32), kind=rc["kind"], **{f"q{k}": W.astype(np.float16) for k, W in enumerate(Ws)},
                 **{f"s{k}": np.ones((1, W.shape[1]), np.float32) for k, W in enumerate(Ws)})
c = AudioCodec.load(f"{D}/audio_codec.npz")
out["final"]["heldout_dB_float16_codec"] = float(np.sqrt(np.mean([((c.decode(l) - m) ** 2).mean() for l, m in zip(latv, melv)])) * 20 / np.log(10))
out["final"]["bytes_float16"] = int(out["final"]["numbers"] * 2)
json.dump(out, open(f"{D}/audio_learn{os.environ.get('TAG', '')}.json", "w"), indent=1); print(json.dumps(out["final"]))
