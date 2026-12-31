"""Iteration on the generator's texture: how strong should the random-phase texture be?
Two measures on held-out prompts: colour layout (32x32 PSNR vs the real model's image, which
rewards blur) and a sharpness/realism check (log radial power spectrum of the 512px image vs
the real images' average, which punishes both blur and noise)."""
import json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "decode"))
from generator import fit, generate, decode_table, small
from fit_decoder import psnr

R = "/srv/ai/projects/nonneural-visual/zimage_ref"

def spectrum(im):
    g = im.astype(np.float32).mean(-1); g -= g.mean()
    P = np.abs(np.fft.rfft2(g)) ** 2
    H = g.shape[0]; r = np.hypot(np.fft.fftfreq(H)[:, None], np.fft.rfftfreq(H)[None])
    b = np.minimum((r / 0.5 * 31).astype(int), 31)
    return np.log10(np.bincount(b.ravel(), P.ravel(), 32) / np.bincount(b.ravel(), minlength=32) + 1e-3)

if __name__ == "__main__":
    lat = np.load(f"{R}/lat.npy").astype(np.float32); img = np.load(f"{R}/img.npy", mmap_mode="r"); meta = json.load(open(f"{R}/meta.json"))
    te = [k for k, m in enumerate(meta) if m["split"] == "test"]
    table = np.load("/srv/ai/projects/nonneural-visual/vae_flux/table_r1x.npy")
    real = np.asarray(img[te]); real_spec = np.mean([spectrum(x) for x in real], 0)
    real_small = small(real.astype(np.float32))
    # the table decoder itself on the real latents: its spectrum is the best this decoder can show
    dec_real = decode_table(lat[te], table, 1, True)
    res = [{"what": "table decoder on the real model's latents", "rgb32_psnr": round(psnr(small(dec_real.astype(np.float32)), real_small), 2),
            "spectrum_gap": round(float(np.abs(np.mean([spectrum(x) for x in dec_real], 0) - real_spec).mean()), 3)}]
    print(json.dumps(res[0]), flush=True)
    M = fit(lat, meta, 8)
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        Z = np.stack([generate(M, meta[k]["subject"], meta[k]["setting"], meta[k]["seed"], texture=t) for k in te])
        out = decode_table(Z, table, 1, True)
        row = {"texture": t, "rgb32_psnr": round(psnr(small(out.astype(np.float32)), real_small), 2),
               "spectrum_gap": round(float(np.abs(np.mean([spectrum(x) for x in out], 0) - real_spec).mean()), 3)}
        res.append(row); print(json.dumps(row), flush=True)
    json.dump(res, open(os.path.join(os.path.dirname(__file__), "texture_sweep.json"), "w"), indent=1)
