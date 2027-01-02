"""Diagnostic only (GPU): decode the code-made latents with the real Z-Image VAE, to separate
the generator's error from the table decoder's error. Not part of the code-only system."""
import json, os, numpy as np, torch
from diffusers import AutoencoderKL
B = "/srv/ai/projects/nonneural-visual"
vae = AutoencoderKL.from_pretrained("/srv/ai/models/Z-Image-Turbo/vae", torch_dtype=torch.float16).cuda().eval(); vae.enable_tiling()
Z = np.load(f"{B}/ours_gen/lat.npy").astype(np.float32)
out = np.zeros((len(Z), Z.shape[2] * 8, Z.shape[3] * 8, 3), np.uint8)
with torch.no_grad():
    for i in range(0, len(Z), 1):
        x = vae.decode(torch.from_numpy(Z[i:i + 1]).cuda().half()).sample
        out[i:i + 1] = ((x.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
os.makedirs(f"{B}/ours_gen_vae", exist_ok=True)
np.save(f"{B}/ours_gen_vae/img.npy", out)
os.system(f"cp {B}/ours_gen/meta.json {B}/ours_gen_vae/meta.json")
print("decoded", out.shape)
