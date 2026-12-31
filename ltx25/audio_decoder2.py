"""Round 2 of the code-only audio decoder (see audio_decoder.py for the setup). Tries longer causal context, a
squared-latent feature (a cheap explicit nonlinearity), clipping at the log floor, and gated tables on the best
features. Also scores waveforms with a floor-aware log-mel distance (bands below peak - 80 dB are clamped), since
plain LSD is dominated by near-silent bins."""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from audio_decoder import load, feats, targets, untarget, ridge, melerr, mel_fb, mel_to_mag, griffin_lim, stft, DB
D = "/srv/ai/projects/nonneural-visual/ltx25"
FLOOR = np.log(1e-5)

def featsq(lat, taps, quad):
    X = feats(lat, taps)
    if not quad: return X
    return np.concatenate([X[..., :-1], X[..., :128 * 1] ** 2 if quad == "sq0" else X[..., :-1] ** 2, X[..., -1:]], -1)

def wavmel_dist(a, b, fb, rng_db=80):
    """RMS difference in dB between the 64-band log-mel of two waveforms, both clamped at (peak of b) - 80 dB."""
    A = fb.T @ np.abs(stft(a)); B = fb.T @ np.abs(stft(b)); n = min(A.shape[1], B.shape[1])
    la, lb = 20 * np.log10(A[:, :n] + 1e-9), 20 * np.log10(B[:, :n] + 1e-9)
    fl = lb.max() - rng_db; la, lb = np.maximum(la, fl), np.maximum(lb, fl)
    return float(np.sqrt(((la - lb) ** 2).mean()))

if __name__ == "__main__":
    z, info, val = load(); tr = ~val
    lat, mel_in, mel_dec = z["lat"].astype(np.float64), z["mel_in"], z["mel_dec"]
    n, C, T, F = lat.shape; Y = targets(mel_dec, T); res = {}
    best = None
    for taps in ([2, 1, 0], [3, 2, 1, 0], [4, 3, 2, 1, 0]):
        for quad in (None, "sq0", "sqall"):
            if quad == "sqall" and len(taps) > 3: continue
            X = featsq(lat, taps, quad)
            for lam in (1e-5, 1e-4):
                W = ridge(X[tr].reshape(-1, X.shape[-1]), Y[tr].reshape(-1, Y.shape[-1]), lam)
                P = untarget(X[val] @ W, T); e = melerr(P, mel_dec[val]); ec = melerr(np.maximum(P, FLOOR), mel_dec[val])
                key = f"taps{len(taps)}_{quad}_{lam}"; res[key] = dict(err=e, err_floorclip=ec, params=int(W.size))
                print(key, round(e, 3), round(ec, 3), W.size, flush=True)
                if best is None or ec < best[0]: best = (ec, taps, quad, lam, W)
    ec, taps, quad, lam, W = best
    res["best"] = dict(err_floorclip=ec, taps=taps, quad=quad, lam=lam, params=int(W.size))
    X = featsq(lat, taps, quad); Xtr = X[tr].reshape(-1, X.shape[-1]); Ytr = Y[tr].reshape(-1, Y.shape[-1])
    key = lambda X: X[..., -129:-1] if False else X[..., 128 * (len(taps) - 1):128 * len(taps)]     # newest latent frame
    gbest = (ec, None)
    for K in (2, 3):
        for shrink in (0.05, 0.2):
            rng = np.random.default_rng(0); kc = key(Xtr); cen = kc[rng.choice(len(kc), K, replace=False)]
            for _ in range(30):
                a = ((kc[:, None] - cen[None]) ** 2).sum(-1).argmin(1)
                cen = np.stack([kc[a == k].mean(0) if (a == k).any() else cen[k] for k in range(K)])
            G = Xtr.T @ Xtr; Bv = Xtr.T @ Ytr; Ws = []
            for k in range(K):
                m = a == k; A_ = Xtr[m].T @ Xtr[m] + shrink * G; A_[np.diag_indices_from(A_)] += lam * np.trace(A_) / len(A_)
                Ws.append(np.linalg.solve(A_, Xtr[m].T @ Ytr[m] + shrink * Bv))
            Xv = X[val]; av = ((key(Xv)[..., None, :] - cen) ** 2).sum(-1).argmin(-1)
            Pv = np.zeros(Xv.shape[:2] + (Y.shape[-1],))
            for k in range(K): Pv[av == k] = Xv[av == k] @ Ws[k]
            P = np.maximum(untarget(Pv, T), FLOOR); e = melerr(P, mel_dec[val])
            res[f"gated_K{K}_s{shrink}"] = dict(err_floorclip=e, params=int(sum(w.size for w in Ws)))
            print(f"gated K={K} shrink {shrink}: {e:.3f}", flush=True)
            if e < gbest[0]: gbest = (e, P, K, shrink, Ws, cen)
    Pfin = gbest[1] if gbest[1] is not None else np.maximum(untarget(X[val] @ W, T), FLOOR)
    res["final"] = dict(err_dB=float(gbest[0]), gated=gbest[1] is not None, K=gbest[2], shrink=gbest[3],
                        numbers=int(sum(w.size for w in gbest[4])) if gbest[4] is not None else int(W.size))
    np.save(f"{D}/audio_val_codemel2.npy", Pfin.astype(np.float32))
    by = {}
    for s in sorted(set(c["name"] for c in info)):
        m = np.array([c["name"] == s for c in np.array(info)[val]]); by[s] = melerr(Pfin[m], mel_dec[val][m])
    res["final"]["by_source"] = by
    # waveforms: floor-aware log-mel distance
    fb = mel_fb(); wav16 = z["wav16"]; wav = z["wav"]; L = wav.shape[1]; vi = np.where(val)[0]
    rows = {"code_GL_vs_realvoc": [], "realmel_GL_vs_realvoc": [], "realvoc_vs_input": [], "inputmel_GL_vs_input": [], "code_GL_vs_input": []}
    for j, i in enumerate(vi):
        ref = wav16[i, 0][:L]; inp = wav[i]
        wc = griffin_lim(mel_to_mag(Pfin[j, 0], fb), L); wr = griffin_lim(mel_to_mag(mel_dec[i, 0], fb), L); wi = griffin_lim(mel_to_mag(mel_in[i, 0], fb), L)
        rows["code_GL_vs_realvoc"].append(wavmel_dist(wc, ref, fb)); rows["realmel_GL_vs_realvoc"].append(wavmel_dist(wr, ref, fb))
        rows["realvoc_vs_input"].append(wavmel_dist(ref, inp, fb)); rows["inputmel_GL_vs_input"].append(wavmel_dist(wi, inp, fb))
        rows["code_GL_vs_input"].append(wavmel_dist(wc, inp, fb))
        np.save(f"{D}/audio_val_wave_{j}.npy", np.stack([inp, ref, wc]).astype(np.float32))
        print(info[i]["name"], {k: round(v[-1], 2) for k, v in rows.items()}, flush=True)
    res["waveform_logmel_dist_dB"] = {k: float(np.mean(v)) for k, v in rows.items()}
    json.dump(res, open(f"{D}/audio_decoder2.json", "w"), indent=1); print(json.dumps(res["final"]), json.dumps(res["waveform_logmel_dist_dB"]))
