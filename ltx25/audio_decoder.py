"""Code-only decoder for the LTX-2.5 audio latent, fitted to the real decoder's outputs (closed-form ridge).
Latent: 8 channels x 16 frequency rows at 25 frames/s. Output: log-mel, 2 channels x 64 bins at 100 frames/s.
Each latent cell (t, f) paints a 4-frame x 4-bin x 2-channel block of log-mel. Tables tried:
  local   : per frequency row, a linear map from the 8 x (time taps) x (3 freq rows) neighbourhood (16 small tables)
  frame   : one linear map from all 128 latent numbers x (time taps) to the whole 4 x 64 x 2 block
  gated   : 'frame' tables, one per cluster of a code rule (k-means on the latent frame), chosen per frame
Then a code-only vocoder: log-mel -> linear magnitude (non-negative least squares on the Slaney filterbank,
done as a fixed pseudo-inverse + clipping) -> Griffin-Lim phase -> 16 kHz waveform.
Scores on held-out clips: log-mel RMS error in dB against the real decoder (and against the real encoder's input,
for scale), and log-spectral distance (LSD, dB) of the waveform against the real vocoder's 16 kHz output."""
import sys, os, json, time, numpy as np
D = "/srv/ai/projects/nonneural-visual/ltx25"
DB = 20 / np.log(10)      # log-mel is ln(magnitude); 1 ln unit = 8.69 dB

def load():
    z = np.load(f"{D}/audio_ref.npz"); info = json.load(open(f"{D}/audio_ref.json"))
    val = np.array([c["val"] for c in info])
    return z, info, val

def feats(lat, taps):
    """lat (n, 8, T, 16) -> per latent frame features (n, T, 128 * len(taps) + 1). Causal or centred taps."""
    n, C, T, F = lat.shape
    x = lat.transpose(0, 2, 1, 3).reshape(n, T, C * F)
    cols = []
    for d in taps:
        y = np.roll(x, d, axis=1)
        if d > 0: y[:, :d] = x[:, :1]
        if d < 0: y[:, d:] = x[:, -1:]
        cols.append(y)
    X = np.concatenate(cols + [np.ones((n, T, 1), x.dtype)], -1)
    return X

def targets(mel, T):
    """mel (n, 2, 4T-3, 64) -> (n, T, 4*64*2): latent frame t paints mel frames 4t-3 .. 4t (causal: frame 0 paints 1)."""
    n = mel.shape[0]
    pad = np.concatenate([np.repeat(mel[:, :, :1], 3, axis=2), mel], 2)    # (n,2,4T,64)
    return pad.reshape(n, 2, T, 4, 64).transpose(0, 2, 3, 4, 1).reshape(n, T, -1)

def untarget(Y, T):
    n = Y.shape[0]
    m = Y.reshape(n, T, 4, 64, 2).transpose(0, 4, 1, 2, 3).reshape(n, 2, 4 * T, 64)
    return m[:, :, 3:]

def ridge(X, Y, lam):
    A = X.T @ X; A[np.diag_indices_from(A)] += lam * np.trace(A) / len(A)
    return np.linalg.solve(A, X.T @ Y)

def melerr(a, b):
    return float(np.sqrt(((a - b) ** 2).mean()) * DB)

# ---------------- code-only vocoder ----------------
def mel_fb(sr=16000, n_fft=1024, n_mels=64):
    """Slaney mel filterbank with area normalisation, as comfy.audio.MelScale builds it (f_max = sr/2)."""
    def hz2mel(f):
        f = np.asarray(f, np.float64)
        return np.where(f >= 1000, 15 + np.log(np.maximum(f, 1e-9) / 1000) / (np.log(6.4) / 27), f / (200 / 3))
    all_f = np.linspace(0, sr // 2, n_fft // 2 + 1)
    mels = np.linspace(hz2mel(0), hz2mel(sr / 2), n_mels + 2)
    fr = 200 / 3 * mels; lr = mels >= 15; fr[lr] = 1000 * np.exp(np.log(6.4) / 27 * (mels[lr] - 15))
    diff = np.diff(fr); sl = fr[None, :] - all_f[:, None]
    fb = np.maximum(0, np.minimum(-sl[:, :-2] / diff[:-1], sl[:, 2:] / diff[1:]))
    fb *= (2 / (fr[2:] - fr[:-2]))[None]
    return fb.astype(np.float32)          # (513, 64)

def stft(x, n_fft=1024, hop=160):
    w = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    xp = np.pad(x, n_fft // 2, mode="reflect")
    nfr = 1 + (len(xp) - n_fft) // hop
    idx = np.arange(n_fft)[None] + hop * np.arange(nfr)[:, None]
    return np.fft.rfft(xp[idx] * w, axis=1).T          # (513, frames)

def istft(S, length, n_fft=1024, hop=160):
    w = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    fr = np.fft.irfft(S.T, n=n_fft, axis=1) * w
    out = np.zeros(n_fft + hop * (fr.shape[0] - 1)); ws = np.zeros_like(out)
    for i, f in enumerate(fr):
        out[i * hop:i * hop + n_fft] += f; ws[i * hop:i * hop + n_fft] += w ** 2
    out /= np.maximum(ws, 1e-8)
    return out[n_fft // 2:n_fft // 2 + length]

def mel_to_mag(logmel, fb, iters=30):
    """log-mel (frames, 64) -> linear magnitude (513, frames): multiplicative NNLS updates from a pseudo-inverse start."""
    M = np.exp(logmel).T                       # (64, frames)
    A = fb.T                                   # (64, 513)
    S = np.maximum(np.linalg.pinv(A) @ M, 1e-6)
    for _ in range(iters):
        S *= (A.T @ M) / np.maximum(A.T @ (A @ S), 1e-9)
    return S

def griffin_lim(mag, length, iters=60, seed=0):
    rng = np.random.default_rng(seed)
    S = mag * np.exp(2j * np.pi * rng.random(mag.shape))
    for _ in range(iters):
        x = istft(S, length)
        A = stft(x)[:, :mag.shape[1]]
        S = mag * np.exp(1j * np.angle(A))
    return istft(S, length)

def lsd(a, b):
    """log-spectral distance in dB between two waveforms (STFT 1024/160)."""
    A, B = np.abs(stft(a)), np.abs(stft(b)); n = min(A.shape[1], B.shape[1])
    la, lb = 20 * np.log10(A[:, :n] + 1e-5), 20 * np.log10(B[:, :n] + 1e-5)
    return float(np.mean(np.sqrt(((la - lb) ** 2).mean(0))))

if __name__ == "__main__":
    z, info, val = load()
    lat, mel_in, mel_dec = z["lat"].astype(np.float64), z["mel_in"], z["mel_dec"]
    n, C, T, F = lat.shape
    tr = ~val
    res = {"n_train": int(tr.sum()), "n_val": int(val.sum())}
    res["real_decoder_vs_input_dB"] = melerr(mel_dec[val], mel_in[val][:, :, :mel_dec.shape[2]])
    Y = targets(mel_dec, T)
    best = None
    for name, taps in [("t0", [0]), ("t-1..1", [1, 0, -1]), ("t-2..2", [2, 1, 0, -1, -2]), ("causal t-2..0", [2, 1, 0])]:
        X = feats(lat, taps)
        for lam in [1e-4, 1e-3, 1e-2]:
            W = ridge(X[tr].reshape(-1, X.shape[-1]), Y[tr].reshape(-1, Y.shape[-1]), lam)
            P = untarget(X[val] @ W, T)
            e = melerr(P, mel_dec[val]); print(f"frame table taps {name} lam {lam}: {e:.2f} dB  params {W.size}", flush=True)
            res[f"frame_{name}_{lam}"] = e
            if best is None or e < best[0]: best = (e, name, taps, lam, W)
    e, name, taps, lam, W = best
    res["best_linear"] = dict(err_dB=e, taps=name, lam=lam, params=int(W.size))
    np.save(f"{D}/audio_table_linear.npy", W.astype(np.float32))
    # gated tables: k-means on the latent frame (code rule), one frame table per cluster; soft fallback to the shared table
    X = feats(lat, taps); Xtr = X[tr].reshape(-1, X.shape[-1]); Ytr = Y[tr].reshape(-1, Y.shape[-1])
    key = lambda X: X[..., 128 * (len(taps) // 2):128 * (len(taps) // 2 + 1)]        # the centre latent frame
    for K in [2, 4, 8]:
        rng = np.random.default_rng(0); kc = key(Xtr); cen = kc[rng.choice(len(kc), K, replace=False)]
        for _ in range(30):
            a = ((kc[:, None] - cen[None]) ** 2).sum(-1).argmin(1)
            cen = np.stack([kc[a == k].mean(0) if (a == k).any() else cen[k] for k in range(K)])
        Ws = []
        for k in range(K):
            m = a == k
            A_ = Xtr[m].T @ Xtr[m] + Xtr.T @ Xtr * 0.05        # shrink toward the shared table's data
            A_[np.diag_indices_from(A_)] += lam * np.trace(A_) / len(A_)
            Ws.append(np.linalg.solve(A_, Xtr[m].T @ Ytr[m] + Xtr.T @ Ytr * 0.05))
        Xv = X[val]; av = ((key(Xv)[..., None, :] - cen) ** 2).sum(-1).argmin(-1)
        Pv = np.zeros(Xv.shape[:2] + (Y.shape[-1],))
        for k in range(K): Pv[av == k] = Xv[av == k] @ Ws[k]
        e = melerr(untarget(Pv, T), mel_dec[val]); res[f"gated_K{K}"] = e
        print(f"gated K={K}: {e:.2f} dB  params {sum(w.size for w in Ws)}", flush=True)
    # by source
    Pbest = untarget(X[val] @ W, T)
    res["by_source"] = {}
    for s in sorted(set(c["name"] for c in info)):
        m = np.array([c["name"] == s for c in np.array(info)[val]])
        res["by_source"][s] = dict(table_vs_real=melerr(Pbest[m], mel_dec[val][m]),
                                   real_vs_input=melerr(mel_dec[val][m], mel_in[val][m][:, :, :mel_dec.shape[2]]))
    np.save(f"{D}/audio_val_codemel.npy", Pbest.astype(np.float32))
    # code-only vocoder on held-out clips: from the code-decoded mel and from the real decoder's mel
    fb = mel_fb(); wav16 = z["wav16"]; wav = z["wav"]; L = wav.shape[1]
    vi = np.where(val)[0]; out = {"gl_code": [], "gl_realmel": [], "realvoc_vs_input": [], "gl_input_mel": []}
    for j, i in enumerate(vi):
        t = time.time()
        ref = wav16[i, 0][:L]
        wc = griffin_lim(mel_to_mag(Pbest[j, 0], fb), L)
        wr = griffin_lim(mel_to_mag(mel_dec[i, 0], fb), L)
        out["gl_code"].append(lsd(wc, ref)); out["gl_realmel"].append(lsd(wr, ref)); out["realvoc_vs_input"].append(lsd(ref, wav[i]))
        out["gl_input_mel"].append(lsd(griffin_lim(mel_to_mag(mel_in[i, 0], fb), L), wav[i]))
        np.save(f"{D}/audio_val_gl_{j}.npy", np.stack([wc, wr]).astype(np.float32))
        print(info[i]["name"], {k: round(v[-1], 2) for k, v in out.items()}, f"{time.time()-t:.0f}s", flush=True)
    res["waveform_LSD_dB"] = {k: float(np.mean(v)) for k, v in out.items()}
    json.dump(res, open(f"{D}/audio_decoder.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
