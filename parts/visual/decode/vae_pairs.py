"""GPU, research only: run the real Z-Image (FLUX.1-type) VAE on Imagenette crops and save
(image, latent, VAE reconstruction) triples, plus a local-linearity probe of the decoder.
The code-only decoders are fitted and scored on these files later, on the CPU."""
import glob, json, os, sys, time, numpy as np, torch
from PIL import Image
from diffusers import AutoencoderKL

VAE = "/srv/ai/models/Z-Image-Turbo/vae"
ROOT = "/home/trevor/Projects/Research/nonneural-vision/data/imagenette2-320"
OUT = "/srv/ai/projects/nonneural-visual/vae_flux"
S = 256

def crop(p):
    im = Image.open(p).convert("RGB"); w, h = im.size; s = S / min(w, h)
    im = im.resize((max(S, round(w * s)), max(S, round(h * s))), Image.BICUBIC); w, h = im.size
    l, t = (w - S) // 2, (h - S) // 2
    return np.asarray(im.crop((l, t, l + S, t + S)))

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    ntr, nva = int(sys.argv[1]), int(sys.argv[2])
    rng = np.random.default_rng(0)
    tr = sorted(glob.glob(f"{ROOT}/train/*/*")); va = sorted(glob.glob(f"{ROOT}/val/*/*"))
    sets = {"train": [tr[i] for i in rng.choice(len(tr), ntr, replace=False)], "val": [va[i] for i in rng.choice(len(va), nva, replace=False)]}
    if sys.argv[3:] == ["crops"]:          # CPU step: cut and cache the crops first
        for split, files in sets.items():
            X = np.lib.format.open_memmap(f"{OUT}/{split}_img.npy", "w+", np.uint8, (len(files), S, S, 3))
            for k, p in enumerate(files):
                X[k] = crop(p)
            X.flush(); print(split, "crops", flush=True)
        sys.exit()
    vae = AutoencoderKL.from_pretrained(VAE, torch_dtype=torch.float32).cuda().eval()
    cfg = dict(vae.config); json.dump({k: v for k, v in cfg.items() if isinstance(v, (int, float, str, list, bool))}, open(f"{OUT}/config.json", "w"))
    t0 = time.time()
    for split, files in sets.items():
        n = len(files)
        X = np.load(f"{OUT}/{split}_img.npy"); R = np.zeros((n, S, S, 3), np.uint8); Z = np.zeros((n, 16, S // 8, S // 8), np.float16)
        for s in range(0, n, 8):
            x = X[s:s + 8]
            with torch.no_grad():
                t = torch.from_numpy(x).cuda().permute(0, 3, 1, 2).float() / 127.5 - 1
                z = vae.encode(t).latent_dist.mean
                r = vae.decode(z).sample
            Z[s:s + 8] = z.cpu().numpy()
            R[s:s + 8] = ((r.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        np.save(f"{OUT}/{split}_rec.npy", R); np.save(f"{OUT}/{split}_lat.npy", Z)
        print(split, n, round(time.time() - t0), "s", flush=True)
    # local linearity: decode z + a*d for random latent directions d of size ~ latent std
    Zv = torch.from_numpy(np.load(f"{OUT}/val_lat.npy")[:8].astype(np.float32)).cuda()
    sd = Zv.std()
    res = {}
    with torch.no_grad():
        base = vae.decode(Zv).sample
        for a in (0.05, 0.2, 0.5, 1.0):
            d = torch.randn_like(Zv) * sd
            plus = vae.decode(Zv + a * d).sample - base
            minus = vae.decode(Zv - a * d).sample - base
            # for a linear map, plus = -minus; share of the change that is odd (linear) in a
            odd = ((plus - minus) / 2).pow(2).sum(); even = ((plus + minus) / 2).pow(2).sum()
            res[str(a)] = {"odd_share": float(odd / (odd + even)), "change_rms": float(plus.pow(2).mean().sqrt())}
        # is the map translation-equivariant and local?  decode a single latent-pixel bump
        z0 = Zv[:1].clone(); h = z0.shape[-1] // 2
        bumps = []
        for c in range(16):
            dz = torch.zeros_like(z0); dz[0, c, h, h] = sd
            bumps.append((vae.decode(z0 + dz).sample - vae.decode(z0).sample)[0].cpu().numpy())
        np.save(f"{OUT}/bumps.npy", np.stack(bumps).astype(np.float32))
    json.dump(res, open(f"{OUT}/linearity.json", "w"), indent=1)
    print("linearity", json.dumps(res), flush=True)
