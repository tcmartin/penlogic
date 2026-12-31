"""Waveform-level scores for the code-only audio path, on held-out clips that are not silent (RMS above -50 dBFS).
Distance = RMS difference of 64-band log-mel (dB) between two waveforms, both floored at the reference's peak - 60 dB,
after the best whole-clip time shift within +-50 ms (the real vocoder output lags its input by about 20 ms)."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from audio_decoder import mel_fb, stft
D = "/srv/ai/projects/nonneural-visual/ltx25"
fb = mel_fb()
def lm(x): return 20 * np.log10(fb.T @ np.abs(stft(x)) + 1e-9)
def dist(a, b, rng=60, maxs=5):
    A, B = lm(a), lm(b); fl = B.max() - rng; A, B = np.maximum(A, fl), np.maximum(B, fl); best = 1e9
    for s in range(-maxs, maxs + 1):
        x = A[:, max(0, s):A.shape[1] + min(0, s)]; y = B[:, max(0, -s):B.shape[1] + min(0, -s)]; n = min(x.shape[1], y.shape[1])
        best = min(best, float(np.sqrt(((x[:, :n] - y[:, :n]) ** 2).mean())))
    return best
info = json.load(open(f"{D}/audio_ref.json")); vi = [i for i, c in enumerate(info) if c["val"]]
gl = {j: np.load(f"{D}/audio_val_gl_{j}.npy") for j in range(len(vi))}          # round 1: [code GL, real-mel GL]
rows = []
for j, i in enumerate(vi):
    inp, ref, wc = np.load(f"{D}/audio_val_wave_{j}.npy")
    if 20 * np.log10(np.sqrt((inp ** 2).mean()) + 1e-12) < -50: continue
    rows.append(dict(name=info[i]["name"], realvoc_vs_input=dist(ref, inp), code_GL_vs_input=dist(wc, inp), code_GL_vs_realvoc=dist(wc, ref),
                     realmel_GL_vs_input=dist(gl[j][1], inp), realmel_GL_vs_realvoc=dist(gl[j][1], ref)))
    print(rows[-1], flush=True)
out = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "name"}; out["n_clips"] = len(rows)
json.dump({"mean": out, "clips": rows}, open(f"{D}/audio_eval.json", "w"), indent=1); print(json.dumps(out))
