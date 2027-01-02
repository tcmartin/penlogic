"""GPU, research only: generate the reference images with the real Z-Image-Turbo for every
prompt in the subject x setting grid (2 seeds each) and keep the final latents."""
import os, sys, time, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from prompts import PAIRS, HELD, text
from diffusers import ZImagePipeline

OUT = "/srv/ai/projects/nonneural-visual/zimage_ref"
os.makedirs(OUT, exist_ok=True)
SIZE, SEEDS = int(sys.argv[1]), (0, 1)
t0 = time.time()
# stage 1: text encoder only, embed every prompt, then free it (keeps GPU peak near 13 GB)
P = "/srv/ai/models/Z-Image-Turbo-bf16"
if os.path.exists(f"{OUT}/prompt_embeds.pt"):
    emb = {tuple(map(int, k.split(","))): v for k, v in torch.load(f"{OUT}/prompt_embeds.pt").items()}
else:
  pipe = ZImagePipeline.from_pretrained(P, transformer=None, vae=None, torch_dtype=torch.bfloat16, device_map="cuda")
  emb = {}
  with torch.no_grad():
    for (i, j) in PAIRS:
        emb[(i, j)] = pipe.encode_prompt(text(i, j), device="cuda", do_classifier_free_guidance=False)[0][0].cpu()
  torch.save({f"{i},{j}": e for (i, j), e in emb.items()}, f"{OUT}/prompt_embeds.pt")
  del pipe; torch.cuda.empty_cache()
print("prompts embedded", round(time.time() - t0), "s", flush=True)
pipe = ZImagePipeline.from_pretrained(P, text_encoder=None, tokenizer=None, torch_dtype=torch.bfloat16, device_map="cuda")
print("loaded", round(time.time() - t0), "s", torch.cuda.max_memory_allocated() / 2**30, "GiB", flush=True)
n = len(PAIRS) * len(SEEDS)
if os.path.exists(f"{OUT}/meta.json"):            # resume after a time-limited session
    lat = np.load(f"{OUT}/lat.npy"); img = np.load(f"{OUT}/img.npy"); meta = json.load(open(f"{OUT}/meta.json"))
else:
    lat = np.zeros((n, 16, SIZE // 8, SIZE // 8), np.float16)
    img = np.zeros((n, SIZE, SIZE, 3), np.uint8)
    meta = []
done = len(meta)
k = 0
t1 = time.time()
for (i, j) in PAIRS:
    for s in SEEDS:
        if k < done:
            k += 1; continue
        g = torch.Generator("cuda").manual_seed(1000 * i + 10 * j + s)
        out = pipe(prompt_embeds=[emb[(i, j)].cuda()], height=SIZE, width=SIZE, num_inference_steps=9, guidance_scale=0.0, generator=g, output_type="latent")
        z = out.images                                   # packed latents in the VAE's scaled space
        with torch.no_grad():
            zz = z / pipe.vae.config.scaling_factor + pipe.vae.config.shift_factor
            x = pipe.vae.decode(zz.to(pipe.vae.dtype)).sample
        lat[k] = zz[0].float().cpu().numpy()
        img[k] = ((x[0].float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
        meta.append({"subject": i, "setting": j, "seed": s, "prompt": text(i, j), "split": "test" if (i, j) in HELD else "train"})
        k += 1
        if k % 12 == 0:
            np.save(f"{OUT}/lat.npy", lat); np.save(f"{OUT}/img.npy", img); json.dump(meta, open(f"{OUT}/meta.json", "w"))
            print(k, "images", round(time.time() - t1), "s", flush=True)
np.save(f"{OUT}/lat.npy", lat); np.save(f"{OUT}/img.npy", img)
json.dump(meta, open(f"{OUT}/meta.json", "w"))
print("done", n, "images", round((time.time() - t1) / n, 2), "s/image", flush=True)
