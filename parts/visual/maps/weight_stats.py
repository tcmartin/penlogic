"""Global weight statistics by depth, for the system maps. For every weight tensor, in file order:
shape, RMS weight, spectral share of the top direction, effective rank (exp of the entropy of the
normalised squared singular values) and the rank needed for 90% of the energy. Tensors are read
one at a time (memory-mapped safetensors, or GGUF dequantised one tensor at a time)."""
import json, sys, numpy as np, torch

def spectrum(W):
    W = W.reshape(W.shape[0], -1).astype(np.float32)
    G = W @ W.T if W.shape[0] <= W.shape[1] else W.T @ W
    ev = np.clip(np.linalg.eigvalsh(G.astype(np.float64)), 0, None)[::-1]
    p = ev / (ev.sum() + 1e-30)
    erank = float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum()))
    r90 = int(np.searchsorted(np.cumsum(p), 0.9) + 1)
    return erank, r90, float(p[0]), len(ev)

def tensors(model):
    if model == "zimage_vae":
        from safetensors import safe_open
        f = safe_open("/srv/ai/models/Z-Image-Turbo/vae/diffusion_pytorch_model.safetensors", "pt")
        for k in f.keys():
            yield k, f.get_tensor(k).float().numpy()
    elif model == "ltx2_vae":
        from safetensors import safe_open
        f = safe_open("/media/trevor/ac1a2184-6372-4fc3-914c-df1aa95655bd/trevor/models/LTX-2/vae/diffusion_pytorch_model.safetensors", "pt")
        for k in f.keys():
            yield k, f.get_tensor(k).float().numpy()
    elif model in ("ltx25_vae", "ltx25_audio_vae"):
        from safetensors import safe_open
        M = "/home/trevor/Projects/distributed-video-pipeline/vendor/ComfyUI/models/vae/"
        f = safe_open(M + ("ltx-2.5-video-vae-conv-bf16.safetensors" if model == "ltx25_vae" else "ltx-2.5-audio-vae-bf16.safetensors"), "pt")
        for k in f.keys():
            if k.endswith(".filter") or "mel_stft" in k:
                continue
            yield k, f.get_tensor(k).float().numpy()
    elif model == "glimmer_vision":
        sys.path.insert(0, "/home/trevor/Projects/Research/nonneural-visual/understand")
        from glimmer_deep import loader, V
        r, T, get = loader(V)
        import re
        keep = {0, 1, 2, 5, 10, 15, 20, 25, 30, 35, 40, 45, 48, 49}      # a sample of depths: the GGUF dequantises slowly
        for k in T:
            m = re.match(r"v\.blk\.(\d+)\.", k)
            if m and int(m.group(1)) not in keep:
                continue
            yield k, get(k)

if __name__ == "__main__":
    model = sys.argv[1]
    rows = []
    for k, w in tensors(model):
        row = {"name": k, "shape": list(w.shape), "rms": float(np.sqrt((w.astype(np.float64) ** 2).mean()))}
        if w.ndim >= 2 and min(w.shape[0], int(np.prod(w.shape[1:]))) >= 3:
            row["erank"], row["rank90"], row["top_share"], row["dim"] = spectrum(w)
        elif w.ndim == 1:
            row["mean"] = float(w.mean()); row["std"] = float(w.std())
        rows.append(row)
        print(json.dumps(row), flush=True)
        del w
    json.dump(rows, open(f"/home/trevor/Projects/Research/nonneural-visual/maps/stats_{model}.json", "w"), indent=0)
