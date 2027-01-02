"""Research only. Step 1 (CPU, "clips"): cut 17-frame 256x256 clips from local videos
(every 2nd frame). Clips from the first 70% of each video are for fitting, the rest held out.
Step 2 (GPU): run the real LTX-2 video VAE (encode -> decode) and keep latents and reconstructions."""
import json, os, sys, time, numpy as np

OUT = "/srv/ai/projects/nonneural-visual/vae_ltx2"
VIDEOS = {"cat": ("/home/trevor/Videos/Bert the Cat vs Cat Balloon-mL3cKY1ptlw.f136.mp4", 59.0, 40),
          "rec": ("/home/trevor/Videos/video1934095787.mp4", 1067.0, 80),
          "screen": ("/home/trevor/Videos/How To Uninstall McAfee Antivirus-bKgf5PaBzyg.f137.mp4", 264.0, 30)}
T, S, STEP = 17, 256, 2

def clip(path, t):
    import imageio_ffmpeg
    gen = imageio_ffmpeg.read_frames(path, input_params=["-ss", f"{t:.2f}"], output_params=["-vf", f"scale=-2:{S}", "-an"], pix_fmt="rgb24")
    meta = next(gen); w, h = meta["size"]
    frames = []
    for k, b in enumerate(gen):
        if k % STEP == 0:
            f = np.frombuffer(b, np.uint8).reshape(h, w, 3)
            l = (w - S) // 2
            frames.append(f[:, l:l + S])
        if len(frames) == T:
            break
    gen.close()
    return np.stack(frames) if len(frames) == T else None

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == "clips":
        data = {"train": [], "val": []}; info = {"train": [], "val": []}
        for name, (path, dur, n) in VIDEOS.items():
            for t in np.linspace(1, dur - 3, n):
                try:
                    c = clip(path, t)
                except Exception as e:
                    print("skip", name, t, str(e)[:60], flush=True); c = None
                if c is None:
                    continue
                s = "train" if t < 0.7 * dur else "val"
                data[s].append(c); info[s].append([name, round(float(t), 2)])
            print(name, len(data["train"]), len(data["val"]), flush=True)
        for s in data:
            np.save(f"{OUT}/{s}_vid.npy", np.stack(data[s]))
        json.dump(info, open(f"{OUT}/clips.json", "w"))
        sys.exit()
    import torch
    from diffusers import AutoencoderKLLTX2Video
    vae = AutoencoderKLLTX2Video.from_pretrained("/media/trevor/ac1a2184-6372-4fc3-914c-df1aa95655bd/trevor/models/LTX-2/vae", torch_dtype=torch.bfloat16).cuda().eval()
    print("vae params", sum(p.numel() for p in vae.parameters()) / 1e6, "M", flush=True)
    t0 = time.time()
    for s in ("train", "val"):
        V = np.load(f"{OUT}/{s}_vid.npy")
        R = np.zeros_like(V); Z = None
        for i in range(len(V)):
            with torch.no_grad():
                x = torch.from_numpy(V[i:i + 1]).cuda().permute(0, 4, 1, 2, 3).to(torch.bfloat16) / 127.5 - 1   # (1,3,T,H,W)
                z = vae.encode(x).latent_dist.mean
                r = vae.decode(z).sample
            if Z is None:
                Z = np.zeros((len(V),) + tuple(z.shape[1:]), np.float16)
            Z[i] = z[0].float().cpu().numpy()
            R[i] = ((r[0].float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 3, 0).cpu().numpy()
        np.save(f"{OUT}/{s}_rec.npy", R); np.save(f"{OUT}/{s}_lat.npy", Z)
        print(s, V.shape, "latent", Z.shape, round(time.time() - t0), "s", flush=True)
    # what one latent value paints: decode a single-voxel bump on top of a real latent
    z0 = torch.from_numpy(np.load(f"{OUT}/val_lat.npy")[:1].astype(np.float32)).cuda().to(torch.bfloat16)
    sd = float(z0.float().std())
    bumps = []
    with torch.no_grad():
        base = vae.decode(z0).sample.float()
        t, h = 1, z0.shape[-1] // 2
        for c in range(z0.shape[1]):
            dz = torch.zeros_like(z0); dz[0, c, t, h, h] = 2 * sd
            bumps.append((vae.decode(z0 + dz).sample.float() - base)[0, :, :, h * 32 - 48:h * 32 + 48, h * 32 - 48:h * 32 + 48].cpu().numpy())
    np.save(f"{OUT}/bumps.npy", np.stack(bumps).astype(np.float16))
    print("bumps done", round(time.time() - t0), "s", flush=True)
