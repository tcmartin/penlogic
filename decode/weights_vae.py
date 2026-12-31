"""Read the Z-Image (FLUX.1-type) VAE decoder from its weights alone, with no data and without
running the model: multiply its convolutions together along the decoder's straight-through
path (conv_in -> ResNet shortcuts -> upsampling convs -> output norm scale -> conv_out),
with each ResNet side branch linearised (GroupNorm -> its scale, SiLU -> slope 1/2) and weighted
by one factor beta. The result is a linear map: each latent channel paints a fixed RGB pattern.
Compared with the table fitted to the real decoder's outputs, and used as a decoder itself with
only 17 fitted numbers (one gain per latent channel + bias), chosen on the training images."""
import json, sys, numpy as np, torch
import torch.nn.functional as F
from safetensors import safe_open
sys.path.insert(0, "/home/trevor/Projects/Research/nonneural-visual/decode")
from fit_decoder import psnr

P = "/srv/ai/models/Z-Image-Turbo/vae/diffusion_pytorch_model.safetensors"
D = "/srv/ai/projects/nonneural-visual/vae_flux"
f = safe_open(P, "pt")
KEYS = set(f.keys())
def w(k): return f.get_tensor(k).float()

def conv(x, name, pad=1):
    return F.conv2d(x, w(name + ".weight"), None, padding=pad)

def resnet(x, pre, beta):
    sc = conv(x, pre + ".conv_shortcut", 0) if pre + ".conv_shortcut.weight" in KEYS else x
    if beta == 0:
        return sc
    h = x * w(pre + ".norm1.weight")[None, :, None, None] * 0.5
    h = conv(h, pre + ".conv1")
    h = h * w(pre + ".norm2.weight")[None, :, None, None] * 0.5
    h = conv(h, pre + ".conv2")
    return sc + beta * h

def linear_decoder(z, beta):
    x = conv(z, "decoder.conv_in")
    for r in range(2):
        x = resnet(x, f"decoder.mid_block.resnets.{r}", beta)
    for b in range(4):
        for r in range(3):
            x = resnet(x, f"decoder.up_blocks.{b}.resnets.{r}", beta)
        if b < 3:
            x = conv(F.interpolate(x, scale_factor=2, mode="nearest"), f"decoder.up_blocks.{b}.upsamplers.0.conv")
    x = x * w("decoder.conv_norm_out.weight")[None, :, None, None] * 0.5
    return conv(x, "decoder.conv_out")

def impulse_patterns(beta, c=7):
    """RGB pattern painted by a unit value in each latent channel at the centre of a c x c latent."""
    z = torch.zeros(16, 16, c, c)
    for k in range(16):
        z[k, k, c // 2, c // 2] = 1
    with torch.no_grad():
        return linear_decoder(z, beta)               # (16, 3, 8c, 8c)

def paint(Z, pats):
    """Decode by stamping each latent channel's pattern (stride 8): a transposed convolution."""
    k = pats.shape[-1]
    return F.conv_transpose2d(torch.from_numpy(Z), pats, stride=8, padding=(k - 8) // 2).numpy()

def fit_gains(Z, R, pats):
    """Least squares for 16 per-channel gains + 1 bias, on training images."""
    A = 0; B = 0
    for s in range(0, len(Z), 10):
        per = np.stack([paint(Z[s:s + 10, k:k + 1], pats[k:k + 1]) for k in range(16)], -1)   # (n,3,H,W,16)
        X = np.concatenate([per.reshape(-1, 16), np.ones((per[..., 0].size, 1))], 1)
        y = (np.asarray(R[s:s + 10]).astype(np.float32) / 127.5 - 1).transpose(0, 3, 1, 2).reshape(-1)
        A = A + X.T @ X; B = B + X.T @ y
    return np.linalg.solve(A + 1e-6 * np.eye(17), B)

def decode_with(Z, pats, g):
    out = paint(Z, pats * torch.tensor(g[:16], dtype=torch.float32)[:, None, None, None]) + g[16]
    return ((out.transpose(0, 2, 3, 1) + 1) * 127.5).clip(0, 255).round().astype(np.uint8)

if __name__ == "__main__":
    torch.set_num_threads(2)
    Ztr = np.load(f"{D}/train_lat.npy")[:300].astype(np.float32); Rtr = np.load(f"{D}/train_rec.npy", mmap_mode="r")[:300]
    Zva = np.load(f"{D}/val_lat.npy")[:200].astype(np.float32); Rva = np.load(f"{D}/val_rec.npy")[:200]
    T = np.load(f"{D}/table_r1.npy")
    # the data table's own impulse response for channel c on a 24x24 crop
    data_pat = np.zeros((16, 3, 24, 24))
    for dy in range(3):
        for dx in range(3):
            blk = T[(dy * 3 + dx) * 16:(dy * 3 + dx + 1) * 16].reshape(16, 8, 8, 3).transpose(0, 3, 1, 2)
            data_pat[:, :, (2 - dy) * 8:(3 - dy) * 8, (2 - dx) * 8:(3 - dx) * 8] = blk
    res = []
    for beta in (0.0, 0.05, 0.1, 0.2, 0.4):
        pats = impulse_patterns(beta)
        m = pats.shape[-1] // 2
        crop = pats[:, :, m - 12:m + 12, m - 12:m + 12].numpy()
        cos = [float((crop[c] * data_pat[c]).sum() / (np.linalg.norm(crop[c]) * np.linalg.norm(data_pat[c]) + 1e-12)) for c in range(16)]
        g = fit_gains(Ztr, Rtr, pats)
        out = decode_with(Zva, pats, g)
        row = {"beta": beta, "cosine_with_data_table_median": round(float(np.median(cos)), 3), "cosine_min": round(min(cos), 3),
               "psnr_vs_vae_with_17_fitted_numbers": round(psnr(out, Rva), 2),
               "energy_inside_own_8x8": round(float((pats[:, :, m - 4:m + 4, m - 4:m + 4] ** 2).sum() / (pats ** 2).sum()), 3)}
        res.append(row); print(json.dumps(row), flush=True)
        np.save(f"{D}/weight_patterns_beta{beta}.npy", pats.numpy())
    pats = impulse_patterns(0.0).numpy()
    rgb = pats.sum((2, 3)); rgb = rgb / (np.abs(rgb).max(1, keepdims=True) + 1e-9)
    res.append({"channel_mean_rgb_direction_beta0": np.round(rgb, 2).tolist()})
    json.dump(res, open("/home/trevor/Projects/Research/nonneural-visual/decode/weights_vae.json", "w"), indent=1)
