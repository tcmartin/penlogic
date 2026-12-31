"""Code-only text-to-image, built from what Z-Image-Turbo's latents show.

What the latents showed: at low resolution, a prompt's latent is close to the sum of a part for
the subject words and a part for the setting words (two-way additive). The rest is texture whose
spectrum depends on the words. So the generator stores, per word group:
  - a low-res latent layout (g x g x 16) for every subject and every setting, plus a shared mean,
  - per-word texture gains (16 numbers) over one shared texture spectrum (16 x 24),
and makes an image by: layout(subject) + layout(setting) + mean, upsampled, plus random-phase
texture noise with the stored spectrum, then decodes the 64x64x16 latent with the table decoder.
No neural network runs. Fitted on the training prompt pairs only; scored on held-out pairs."""
import json, os, sys, numpy as np
from scipy.ndimage import zoom
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "decode"))
from prompts import SUBJECTS, SETTINGS, TRAIN, TEST, HELD
from fit_decoder import inputs, untarget, psnr

R = "/srv/ai/projects/nonneural-visual/zimage_ref"
NB = 24

def pool(Z, g):
    n, C, H, W = Z.shape
    f = H // g
    return Z.reshape(n, C, g, f, g, f).mean((3, 5))

def radial_bins(H):
    fy = np.fft.fftfreq(H)[:, None]; fx = np.fft.rfftfreq(H)[None]
    r = np.hypot(fy, fx) / 0.5 * (NB - 1)
    return np.minimum(np.round(r).astype(int), NB - 1)

def fit(lat, meta, g):
    tr = [k for k, m in enumerate(meta) if (m["subject"], m["setting"]) not in HELD]
    L = pool(lat[tr], g); s = np.array([meta[k]["subject"] for k in tr]); t = np.array([meta[k]["setting"] for k in tr])
    mu = L.mean(0); A = np.zeros((len(SUBJECTS),) + mu.shape); B = np.zeros((len(SETTINGS),) + mu.shape)
    for _ in range(20):                                    # backfitting for the two-way additive model
        for i in range(len(SUBJECTS)):
            A[i] = (L[s == i] - mu - B[t[s == i]]).mean(0)
        for j in range(len(SETTINGS)):
            B[j] = (L[t == j] - mu - A[s[t == j]]).mean(0)
        mu = (L - A[s] - B[t]).mean(0)
    # texture: residual after removing the upsampled low-res layout
    H = lat.shape[-1]
    D = lat[tr] - np.stack([zoom(x, (1, H / g, H / g), order=1) for x in L])
    Dc = D.transpose(0, 2, 3, 1).reshape(-1, 16)
    U = np.linalg.eigh(np.cov(Dc, rowvar=False))[1][:, ::-1]         # channel PCs of the texture
    P = np.abs(np.fft.rfft2(np.einsum("ck,nchw->nkhw", U, D))) ** 2    # (n,16,H,H/2+1)
    rb = radial_bins(H)
    spec = np.stack([[np.bincount(rb.ravel(), P[n, c].ravel(), NB) / np.bincount(rb.ravel(), minlength=NB) for c in range(16)] for n in range(len(tr))])  # (n,16,NB)
    shared = np.sqrt(spec.mean(0))
    gain_s = np.stack([np.sqrt(spec[s == i].mean((0, 2)) / spec.mean((0, 2))) for i in range(len(SUBJECTS))])
    gain_t = np.stack([np.sqrt(spec[t == j].mean((0, 2)) / spec.mean((0, 2))) for j in range(len(SETTINGS))])
    return dict(mu=mu, A=A, B=B, U=U, shared=shared, gain_s=gain_s, gain_t=gain_t, g=g)

def quantise_model(M, bits):
    if bits >= 32:
        return M
    q = 2 ** (bits - 1) - 1
    out = dict(M)
    for k in ("mu", "A", "B", "U", "shared", "gain_s", "gain_t"):
        s = np.abs(M[k]).max() / q
        out[k] = np.round(M[k] / s) * s
    return out

def model_numbers(M):
    return sum(M[k].size for k in ("mu", "A", "B", "U", "shared", "gain_s", "gain_t"))

def generate(M, i, j, seed, H=64, texture=1.0):
    g = M["g"]
    L = M["mu"] + M["A"][i] + M["B"][j]
    z = zoom(L, (1, H / g, H / g), order=3)
    if texture > 0:
        rng = np.random.default_rng(seed)
        amp = M["shared"] * np.sqrt(M["gain_s"][i] * M["gain_t"][j])[:, None]    # (16,NB)
        rb = radial_bins(H)
        Fn = np.fft.rfft2(rng.standard_normal((16, H, H))) / H                # unit power per bin
        tex = np.fft.irfft2(Fn * amp[:, rb], s=(H, H))
        z = z + texture * np.einsum("ck,khw->chw", M["U"], tex)
    return z.astype(np.float32)

def decode_table(Z, table, r, extra):
    n, C, h, w = Z.shape
    return untarget(inputs(Z, r, extra) @ table, n, h * 8, w * 8)

def r2(pred, target):
    return 1 - ((pred - target) ** 2).sum() / ((target - target.mean(0)) ** 2).sum()

def small(img, s=32):
    n, H, W, _ = img.shape
    return img.reshape(n, s, H // s, s, W // s, 3).mean((2, 4))

if __name__ == "__main__":
    lat = np.load(f"{R}/lat.npy").astype(np.float32); img = np.load(f"{R}/img.npy", mmap_mode="r")
    meta = json.load(open(f"{R}/meta.json"))
    te = [k for k, m in enumerate(meta) if m["split"] == "test"]
    table = np.load("/srv/ai/projects/nonneural-visual/vae_flux/table_r1x.npy")
    res = []
    # ceiling for layout: how well does the real model's seed-0 image predict its seed-1 image
    s0 = [k for k in te if meta[k]["seed"] == 0]; s1 = [k for k in te if meta[k]["seed"] == 1]
    real_small = small(np.asarray(img[te]).astype(np.float32))
    for g in (2, 4, 8, 16):
        Lte = pool(lat[te], g)
        ceil = r2(pool(lat[s0], g), pool(lat[s1], g))
        M = fit(lat, meta, g)
        for bits in (32, 8, 6, 4):
            Mq = quantise_model(M, bits)
            pred = np.stack([pool(generate(Mq, meta[k]["subject"], meta[k]["setting"], 0, texture=0)[None], g)[0] for k in te])
            row = {"grid": g, "bits": bits, "numbers": int(model_numbers(M)), "bytes": int(model_numbers(M) * min(bits, 16) // 8),
                   "layout_r2_vs_real_latent": round(float(r2(pred, Lte)), 3), "real_seed0_vs_seed1_r2": round(float(ceil), 3)}
            if bits == 6:
                Z = np.stack([generate(Mq, meta[k]["subject"], meta[k]["setting"], meta[k]["seed"]) for k in te])
                ours = decode_table(Z, table, 1, True)
                row["rgb32_psnr_vs_real_image"] = round(psnr(small(ours.astype(np.float32)), real_small), 2)
                row["real_seed0_vs_seed1_rgb32_psnr"] = round(psnr(small(np.asarray(img[s0]).astype(np.float32)), small(np.asarray(img[s1]).astype(np.float32))), 2)
                # baselines: a single average image for every prompt, and setting-only
                mean_img = small(np.asarray(img[[k for k in range(len(meta)) if meta[k]["split"] == "train"]]).astype(np.float32)).mean(0, keepdims=True)
                row["rgb32_psnr_one_average_image"] = round(psnr(np.repeat(mean_img, len(te), 0), real_small), 2)
                if g == 8:
                    os.makedirs("/srv/ai/projects/nonneural-visual/ours_gen", exist_ok=True)
                    np.save("/srv/ai/projects/nonneural-visual/ours_gen/img.npy", ours)
                    np.save("/srv/ai/projects/nonneural-visual/ours_gen/lat.npy", Z.astype(np.float16))
                    json.dump([meta[k] for k in te], open("/srv/ai/projects/nonneural-visual/ours_gen/meta.json", "w"))
                    np.savez("/srv/ai/projects/nonneural-visual/ours_gen/model_g8.npz", **{k: v for k, v in Mq.items()})
            res.append(row); print(json.dumps(row), flush=True)
    json.dump(res, open(os.path.join(os.path.dirname(__file__), "generator_results.json"), "w"), indent=1)
