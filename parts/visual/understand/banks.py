"""Read the first-layer patch filters of three vision encoders and describe what they are.
Each tensor is read on its own (memory-mapped); no model is built.

For every bank: PCA spectrum, share of energy in brightness vs colour, the dominant spatial
frequency and orientation of each filter, and a picture of the filters. Saves the banks as
float32 arrays in a common layout (F, 3, k, k) for the classification tests."""
import glob, json, os, sys, numpy as np, torch
from PIL import Image

OUT = "/srv/ai/projects/nonneural-visual/banks"
os.makedirs(OUT, exist_ok=True)

def qwen35():
    from safetensors import safe_open
    f = glob.glob("/srv/ai/models/huggingface/models--Qwen--Qwen3.5-0.8B/snapshots/*/*.safetensors") + \
        glob.glob("/home/trevor/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/*/*.safetensors")
    for p in f:
        with safe_open(p, "pt") as s:
            if "model.visual.patch_embed.proj.weight" in s.keys():
                w = s.get_tensor("model.visual.patch_embed.proj.weight").float()  # (768,3,2,16,16)
                return w.sum(2).numpy(), w[:, :, 0].numpy(), w[:, :, 1].numpy(), [0.5] * 3, [0.5] * 3
    raise SystemExit("qwen weights not found")

def qwen4_mmproj():
    import gguf
    r = gguf.GGUFReader("/srv/ai/models/qwen4-35b-a3b/mmproj/mmproj-F16.gguf")
    t = {x.name: x for x in r.tensors}
    a = np.array(t["v.patch_embd.weight"].data, dtype=np.float32)    # numpy order (1152,3,16,16)
    b = np.array(t["v.patch_embd.weight.1"].data, dtype=np.float32)
    return a + b, a, b, [0.5] * 3, [0.5] * 3

def glimmer_mmproj():
    import gguf
    r = gguf.GGUFReader("/srv/ai/models/muse-glimmer-1.5-30b/mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")
    t = {x.name: x for x in r.tensors}
    a = np.array(t["v.patch_embd.weight"].data, dtype=np.float32)    # (1536,3,14,14), stored F32
    b = np.array(t["v.patch_embd.weight.1"].data, dtype=np.float32)
    return a + b, a, b, [0.5] * 3, [0.5] * 3

def dinov2():
    sd = torch.load("/srv/ai/models/dinov2-vitg14-reg4/dinov2_vitg14_reg4_pretrain.pth", map_location="cpu", weights_only=True, mmap=True)
    w = sd["patch_embed.proj.weight"].float().numpy().copy()
    del sd
    return w, None, None, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

def describe(w):
    F, C, k, _ = w.shape
    X = w.reshape(F, -1)
    X0 = X - X.mean(0)
    s = np.linalg.svd(X0, compute_uv=False) ** 2
    cum = np.cumsum(s) / s.sum()
    lum = w.mean(1, keepdims=True)                        # same pattern in R, G and B
    lum_share = float((lum ** 2).sum() * C / (w ** 2).sum())
    dc = w.mean((2, 3))                                   # flat colour part of each filter
    dc_share = float((dc ** 2).sum() * k * k / (w ** 2).sum())
    # dominant frequency/orientation of each filter's brightness pattern
    L = lum[:, 0]
    P = np.abs(np.fft.fft2(L)) ** 2
    P[:, 0, 0] = 0
    fy = np.fft.fftfreq(k)[:, None] * np.ones((1, k)); fx = np.ones((k, 1)) * np.fft.fftfreq(k)[None]
    idx = P.reshape(F, -1).argmax(1)
    freq = np.hypot(fy.ravel()[idx], fx.ravel()[idx])
    ori = (np.degrees(np.arctan2(fy.ravel()[idx], fx.ravel()[idx])) % 180)
    peak_share = P.reshape(F, -1).max(1) * 2 / (P.reshape(F, -1).sum(1) + 1e-12)   # +-f pair
    norms = np.linalg.norm(X, axis=1)
    return {
        "filters": F, "kernel": k,
        "pcs_for_90_95_99pct": [int(np.searchsorted(cum, q) + 1) for q in (0.9, 0.95, 0.99)],
        "brightness_energy_share": round(lum_share, 3),
        "flat_colour_energy_share": round(dc_share, 3),
        "median_peak_frequency_cycles_per_px": round(float(np.median(freq)), 3),
        "share_filters_single_frequency_over_half": round(float((peak_share > 0.5).mean()), 3),
        "orientation_hist_0_45_90_135": np.histogram(ori, bins=[0, 22.5, 67.5, 112.5, 157.5, 180])[0].tolist(),
        "norm_ratio_max_median": round(float(norms.max() / np.median(norms)), 2),
        "dead_filters_norm_below_5pct_median": int((norms < 0.05 * np.median(norms)).sum()),
    }

def picture(w, path, n=256):
    F, C, k, _ = w.shape
    order = np.argsort(-np.linalg.norm(w.reshape(F, -1), axis=1))[:n]
    g = int(np.ceil(np.sqrt(len(order))))
    im = np.ones((g * (k + 1), g * (k + 1), 3))
    for t, f in enumerate(order):
        a = w[f].transpose(1, 2, 0)
        a = 0.5 + a / (2 * np.abs(a).max() + 1e-9)
        i, j = divmod(t, g)
        im[i * (k + 1):i * (k + 1) + k, j * (k + 1):j * (k + 1) + k] = a
    Image.fromarray((im * 255).astype(np.uint8)).resize((g * (k + 1) * 4,) * 2, Image.NEAREST).save(path)

if __name__ == "__main__":
    rep = {}
    only = sys.argv[1:]
    for name, fn in (("qwen35_08b", qwen35), ("qwen4_35b_mmproj", qwen4_mmproj), ("dinov2_g14", dinov2), ("glimmer_mmproj", glimmer_mmproj)):
        if only and name not in only:
            continue
        w, f0, f1, mean, std = fn()
        np.save(f"{OUT}/{name}.npy", w.astype(np.float32))
        json.dump({"mean": mean, "std": std}, open(f"{OUT}/{name}.json", "w"))
        d = describe(w)
        if f0 is not None:   # the two temporal taps of a video patch: same or opposite?
            c = (f0 * f1).sum((1, 2, 3)) / (np.linalg.norm(f0.reshape(len(f0), -1), axis=1) * np.linalg.norm(f1.reshape(len(f1), -1), axis=1) + 1e-9)
            d["frame0_frame1_cosine_median"] = round(float(np.median(c)), 3)
            d["share_filters_motion_like_cos_below_0"] = round(float((c < 0).mean()), 3)
            diff = f1 - f0
            d["temporal_difference_energy_share"] = round(float((diff ** 2).sum() / ((f0 ** 2).sum() + (f1 ** 2).sum())), 3)
        rep[name] = d
        picture(w, f"/home/trevor/Projects/Research/nonneural-visual/understand/filters_{name}.png")
        print(name, json.dumps(d), flush=True)
    old = json.load(open("/home/trevor/Projects/Research/nonneural-visual/understand/banks_report.json")) if only else {}
    old.update(rep)
    json.dump(old, open("/home/trevor/Projects/Research/nonneural-visual/understand/banks_report.json", "w"), indent=1)
