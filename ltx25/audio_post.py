"""Stage 2 for the code-only audio decoder: a post-filter in the log-mel domain. The stage-1 codec (audio_codec_r6.npz)
decodes every pool clip; then, for each of the 64 mel bands separately, a small ridge regression predicts the real
decoder's value from the stage-1 values in a 3-frame x 5-band window around it, their squares, and a bias
(31 numbers per band, 1,984 in all). Fitted on the pool (audio_ref training + audio_more clips); scored once on
the held-out clips. Cheap and local, like the decoder's last convolutions."""
import sys, os, glob, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from audio_codec import AudioCodec, FLOOR
from audio_decoder import load, melerr
D = "/srv/ai/projects/nonneural-visual/ltx25"
TAG = os.environ.get("TAG", "r6"); c = AudioCodec.load(f"{D}/audio_codec_{TAG}.npz")
z, info, val = load(); mores = [np.load(p) for p in sorted(glob.glob(f"{D}/audio_more*.npz"))]
lat = np.concatenate([z["lat"][~val]] + [m["lat"] for m in mores]); mel = np.concatenate([z["mel_dec"][~val]] + [m["mel_dec"] for m in mores])
S1 = np.stack([c.decode(l) for l in lat])[:, 0]; S1v = np.stack([c.decode(l) for l in z["lat"][val]])[:, 0]
def feats_band(S, f):
    """(n, T, 64) -> (n, T, 31): stage-1 values at frames t-1..t+1 and bands f-2..f+2, their squares / 10, a bias."""
    P = np.pad(S, ((0, 0), (1, 1), (2, 2)), mode="edge"); T = S.shape[1]
    w = np.stack([P[:, 1 + dt:1 + dt + T, 2 + f + df] for dt in (-1, 0, 1) for df in (-2, -1, 0, 1, 2)], -1)
    return np.concatenate([w, w ** 2 / 10, np.ones(w.shape[:-1] + (1,))], -1)
y = mel[:, 0]; W = np.zeros((64, 31)); P = np.zeros_like(S1v)
for f in range(64):
    A = feats_band(S1, f).reshape(-1, 31).astype(np.float64); A2 = A.T @ A; A2[np.diag_indices_from(A2)] += 1e-6 * np.trace(A2) / 31
    W[f] = np.linalg.solve(A2, A.T @ y[:, :, f].reshape(-1)); P[:, :, f] = feats_band(S1v, f) @ W[f]
P = np.maximum(P, FLOOR)
res = dict(stage1_heldout_dB=melerr(S1v, z["mel_dec"][val][:, 0]), stage2_heldout_dB=melerr(P, z["mel_dec"][val][:, 0]), post_numbers=int(W.size))
np.save(f"{D}/audio_post_{TAG}.npy", W.astype(np.float32)); json.dump(res, open(f"{D}/audio_post_{TAG}.json", "w"), indent=1); print(json.dumps(res))
