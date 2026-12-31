"""The Z-Image VAE encoder read the same way as the decoder (weights only, no data, model not run):
compose conv_in -> ResNet shortcuts -> stride-2 downsampling convs -> output norm scale ->
conv_out (the 16 mean channels). This gives, for each latent channel, the pixel pattern it reads.
Questions: does each channel read the same pattern its decoder counterpart paints (a matched
pair, like an orthogonal transform)? And how well do these weight-only readings predict the real
latents, with 32 fitted numbers (a gain and offset per channel)?"""
import json, sys, numpy as np, torch
import torch.nn.functional as F
from safetensors import safe_open
sys.path.insert(0, "/home/trevor/Projects/Research/nonneural-visual/decode")

P = "/srv/ai/models/Z-Image-Turbo/vae/diffusion_pytorch_model.safetensors"
D = "/srv/ai/projects/nonneural-visual/vae_flux"
f = safe_open(P, "pt"); KEYS = set(f.keys())
w = lambda k: f.get_tensor(k).float()

def enc(x):
    x = F.conv2d(x, w("encoder.conv_in.weight"), padding=1)
    for b in range(4):
        for r in range(2):
            pre = f"encoder.down_blocks.{b}.resnets.{r}"
            if pre + ".conv_shortcut.weight" in KEYS:
                x = F.conv2d(x, w(pre + ".conv_shortcut.weight"))
        if f"encoder.down_blocks.{b}.downsamplers.0.conv.weight" in KEYS:
            x = F.conv2d(F.pad(x, (0, 1, 0, 1)), w(f"encoder.down_blocks.{b}.downsamplers.0.conv.weight"), stride=2)
    x = x * w("encoder.conv_norm_out.weight")[None, :, None, None] * 0.5
    return F.conv2d(x, w("encoder.conv_out.weight")[:16], padding=1)

if __name__ == "__main__":
    torch.set_num_threads(2)
    # reading patterns: gradient of the centre latent value of each channel with respect to the pixels
    S = 64
    x = torch.zeros(1, 3, S, S, requires_grad=True)
    z = enc(x)
    pats = []
    for c in range(16):
        g, = torch.autograd.grad(z[0, c, S // 16, S // 16], x, retain_graph=True)
        pats.append(g[0].numpy())
    pats = np.stack(pats)                                            # (16, 3, 64, 64), centred at pixel 36
    dec = np.load(f"{D}/weight_patterns_beta0.0.npy")              # (16, 3, 56, 56), centred at pixel 28
    e = (pats ** 2).sum((0, 1)); yy, xx = np.mgrid[:S, :S]
    cy, cx = int(round((e * yy).sum() / e.sum())), int(round((e * xx).sum() / e.sum()))   # centre of what is read
    ed = (dec ** 2).sum((0, 1)); yd, xd = np.mgrid[:56, :56]
    dy, dx = int(round((ed * yd).sum() / ed.sum())), int(round((ed * xd).sum() / ed.sum()))
    h = 20
    a = pats[:, :, cy - h:cy + h, cx - h:cx + h]; b = dec[:, :, dy - h:dy + h, dx - h:dx + h]
    cos = (a * b).sum((1, 2, 3)) / (np.linalg.norm(a.reshape(16, -1), axis=1) * np.linalg.norm(b.reshape(16, -1), axis=1))
    # cross-channel: is encoder channel c closest to decoder channel c?
    A = a.reshape(16, -1); A /= np.linalg.norm(A, axis=1, keepdims=True); B = b.reshape(16, -1); B /= np.linalg.norm(B, axis=1, keepdims=True)
    M = A @ B.T
    res = {"cosine_encoder_read_vs_decoder_paint_per_channel": np.round(cos, 3).tolist(),
           "diagonal_is_best_match_count": int((np.abs(M).argmax(1) == np.arange(16)).sum())}
    # predictive test on real latents
    X = np.load(f"{D}/val_img.npy")[:200]; Z = np.load(f"{D}/val_lat.npy")[:200].astype(np.float32)
    Xt = np.load(f"{D}/train_img.npy")[:200]; Zt = np.load(f"{D}/train_lat.npy")[:200].astype(np.float32)
    def run(X):
        with torch.no_grad():
            return np.concatenate([enc(torch.from_numpy(X[i:i + 10]).permute(0, 3, 1, 2).float() / 127.5 - 1).numpy() for i in range(0, len(X), 10)])
    Et, Ev = run(Xt), run(X)
    r2 = []
    for c in range(16):
        A_ = np.stack([Et[:, c].ravel(), np.ones(Et[:, c].size)], 1)
        coef = np.linalg.lstsq(A_, Zt[:, c].ravel(), rcond=None)[0]
        pred = Ev[:, c] * coef[0] + coef[1]
        r2.append(1 - ((pred - Z[:, c]) ** 2).sum() / ((Z[:, c] - Z[:, c].mean()) ** 2).sum())
    res["latent_r2_per_channel_weight_only_encoder"] = np.round(r2, 3).tolist()
    res["latent_r2_median"] = round(float(np.median(r2)), 3)
    np.save(f"{D}/weight_encoder_patterns.npy", pats.astype(np.float32))
    json.dump(res, open("/home/trevor/Projects/Research/nonneural-visual/decode/weights_encoder.json", "w"), indent=1)
    print(json.dumps(res))
