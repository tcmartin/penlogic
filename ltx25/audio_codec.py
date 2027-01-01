"""The code-only LTX-2.5 audio decoder as a deliverable: latent (8 x T x 16, normalised as the transformer outputs it)
-> log-mel (2 x 4T-3 x 64). Two linear tables on explicit features of the three newest latent frames, one chosen per
frame by a nearest-centroid rule. Tables stored as float16 (6- and 8-bit storage cost 3.7 and 1.5 dB, see audio_decoder3.json).
Build: python audio_codec.py  (fits on the training clips of audio_ref.npz and writes $D/audio_codec.npz)."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
D = "/srv/ai/projects/nonneural-visual/ltx25"; FLOOR = float(np.log(1e-5)); KIND = os.environ.get("CODEC_KIND", "sq")

GROUPS = ["sq", "prod", "hinge", "abs", "cube", "tap3", "xfreq", "sq3", "h5", "h5z1"]
def features(lat, kind=KIND):
    """lat (8, T, 16) or (n, 8, T, 16) -> (..., T, nfeat). kind: '+'-joined groups added to the three newest frames.
    The newest frame z0 always sits at columns 256:384 (used by the gating rule)."""
    one = lat.ndim == 3
    if one: lat = lat[None]
    n, C, T, F = lat.shape
    x = lat.transpose(0, 2, 1, 3).reshape(n, T, C * F).astype(np.float64)
    def back(d):
        y = np.roll(x, d, axis=1); y[:, :d] = x[:, :1]; return y
    z2, z1, z0 = back(2), back(1), x
    parts = [z2, z1, z0]; g = set(kind.split("+")) if kind else set()
    if "sq" in g: parts += [z2 ** 2, z1 ** 2, z0 ** 2]
    if "prod" in g: parts += [z0 * z1, z1 * z2]
    if "hinge" in g: parts += [np.maximum(z0 - 1, 0), np.maximum(-z0 - 1, 0)]
    if "abs" in g: parts += [np.abs(z0), np.abs(z1)]
    if "h5" in g: parts += [np.maximum(z0 - h, 0) for h in (0.0, 0.75, 1.5)] + [np.maximum(-z0 - h, 0) for h in (0.75, 1.5)]
    if "h5z1" in g: parts += [np.maximum(z1 - h, 0) for h in (0.0, 0.75, 1.5)] + [np.maximum(-z1 - h, 0) for h in (0.75, 1.5)]
    if "cube" in g: parts += [z0 ** 3]
    if "tap3" in g: parts += [back(3)]
    if "sq3" in g: parts += [back(3) ** 2]
    if "xfreq" in g:                                   # same channel, neighbouring frequency rows
        z = z0.reshape(n, T, C, F); parts += [(z * np.roll(z, 1, -1)).reshape(n, T, -1), (z * np.roll(z, -1, -1)).reshape(n, T, -1)]
    X = np.concatenate(parts + [np.ones((n, T, 1))], -1)
    return X[0] if one else X

def q6(W):
    """float16 storage; the scale array is kept for format compatibility (all ones)."""
    return W.astype(np.float16), np.ones((1, W.shape[1]), np.float32)

class AudioCodec:
    def __init__(self, cen, Wq, Ws, kind):
        self.cen, self.W, self.kind = cen, [q.astype(np.float32) * s for q, s in zip(Wq, Ws)], kind
    @staticmethod
    def load(p):
        z = np.load(p); K = len(z["cen"])
        return AudioCodec(z["cen"], [z[f"q{k}"] for k in range(K)], [z[f"s{k}"] for k in range(K)], str(z["kind"]))
    def decode(self, lat):
        X = features(lat, self.kind); T = X.shape[0]
        k = ((X[:, 256:384][:, None] - self.cen[None]) ** 2).sum(-1).argmin(1)
        Y = np.zeros((T, self.W[0].shape[1]), np.float32)
        for j, W in enumerate(self.W): Y[k == j] = X[k == j] @ W
        m = Y.reshape(T, 4, 64, 2).transpose(3, 0, 1, 2).reshape(2, 4 * T, 64)[:, 3:]
        return np.maximum(m, FLOOR)

if __name__ == "__main__":
    from audio_decoder import load, targets
    from audio_decoder3 import gated
    z, info, val = load(); lat = z["lat"].astype(np.float64); T = lat.shape[2]
    X = features(lat); Y = targets(z["mel_dec"], T); tr = ~val
    Xtr, Ytr = X[tr].reshape(-1, X.shape[-1]), Y[tr].reshape(-1, Y.shape[-1])
    rng = np.random.default_rng(0); key = lambda A: A[..., 256:384]
    Ws, _ = gated(Xtr, Ytr, X[val], 2, 1e-5, 0.05, key)
    # recover the centroids the same way gated() made them
    kc = key(Xtr); cen = kc[rng.choice(len(kc), 2, replace=False)]
    for _ in range(30):
        a = ((kc[:, None] - cen[None]) ** 2).sum(-1).argmin(1)
        cen = np.stack([kc[a == k].mean(0) if (a == k).any() else cen[k] for k in range(2)])
    out = {"cen": cen.astype(np.float32), "kind": KIND}
    for k, W in enumerate(Ws):
        q, s = q6(W); out[f"q{k}"] = q; out[f"s{k}"] = s
    np.savez(f"{D}/audio_codec.npz", **out)
    c = AudioCodec.load(f"{D}/audio_codec.npz"); vi = np.where(val)[0]
    err = [np.sqrt(((c.decode(lat[i]) - z["mel_dec"][i]) ** 2).mean()) for i in vi]
    nb = sum(out[f"q{k}"].size for k in range(2)) * 2 + out["cen"].size * 4
    res = dict(kind=KIND, heldout_logmel_err_dB=float(np.sqrt(np.mean(np.square(err))) * 20 / np.log(10)), bytes_float16=int(nb), numbers=int(sum(out[f"q{k}"].size for k in range(2))))
    json.dump(res, open(f"{D}/audio_codec.json", "w"), indent=1); print(json.dumps(res))
