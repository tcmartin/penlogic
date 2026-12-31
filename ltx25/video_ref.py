"""Reference data for the LTX-2.5 video VAE (a probe, run on CPU, logged): encode and decode the same 17-frame
256x256 clips the LTX-2 study used (cat video, home recording, screen capture), so 2.5 and 2 can be compared.
Saves latents (normalised, as the transformer sees them) and decoded frames. Resumes from partial files."""
import sys, os, json, time, numpy as np, torch
sys.path.insert(0, "/home/trevor/Projects/distributed-video-pipeline/vendor/ComfyUI")
torch.set_num_threads(2)
import comfy.cli_args; comfy.cli_args.args.cpu = True
from safetensors.torch import load_file
from safetensors import safe_open
import comfy.ldm.lightricks.vae.causal_video_autoencoder as cva
D = "/srv/ai/projects/nonneural-visual/ltx25"; S = "/srv/ai/projects/nonneural-visual/vae_ltx2"
VV = "/home/trevor/Projects/distributed-video-pipeline/vendor/ComfyUI/models/vae/ltx-2.5-video-vae-conv-bf16.safetensors"

if __name__ == "__main__":
    split = sys.argv[1]; step = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    cfg = json.loads(safe_open(VV, "pt").metadata()["config"])["vae"]
    vae = cva.VideoVAE(version=2, config=cfg)
    sd = {k: v.float() for k, v in load_file(VV).items()}
    print(vae.load_state_dict(sd, strict=False), flush=True); del sd
    vae = vae.float().eval()
    V = np.load(f"{S}/{split}_vid.npy", mmap_mode="r"); idx = list(range(0, len(V), step))
    fl, fr = f"{D}/v25_{split}_lat.npy", f"{D}/v25_{split}_rec.npy"
    lat = np.lib.format.open_memmap(fl, "w+" if not os.path.exists(fl) else "r+", np.float16, (len(idx), 128, 3, 8, 8))
    rec = np.lib.format.open_memmap(fr, "w+" if not os.path.exists(fr) else "r+", np.uint8, (len(idx), 17, 256, 256, 3))
    json.dump(idx, open(f"{D}/v25_{split}_idx.json", "w"))
    with torch.no_grad():
        for j, i in enumerate(idx):
            if rec[j].any(): continue
            t = time.time()
            x = torch.from_numpy(np.array(V[i])).float().permute(3, 0, 1, 2)[None] / 127.5 - 1
            z = vae.encode(x); t1 = time.time()
            y = vae.decode(z)
            lat[j] = z[0].numpy().astype(np.float16)
            rec[j] = ((y[0].permute(1, 2, 3, 0).clamp(-1, 1) + 1) * 127.5).round().numpy().astype(np.uint8)
            lat.flush(); rec.flush()
            print(split, j, i, tuple(z.shape), tuple(y.shape), f"enc {t1-t:.1f}s dec {time.time()-t1:.1f}s", flush=True)
    print("VIDEO_REF_DONE", split)
