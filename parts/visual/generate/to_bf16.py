"""Make a bf16 copy of the Z-Image-Turbo transformer (the download is fp32, 24 GB) so it loads in
half the time. One shard at a time; other components are symlinked."""
import json, os, glob, torch
from safetensors import safe_open
from safetensors.torch import save_file

SRC, DST = "/srv/ai/models/Z-Image-Turbo", "/srv/ai/models/Z-Image-Turbo-bf16"
os.makedirs(f"{DST}/transformer", exist_ok=True)
for name in os.listdir(SRC):
    if name not in ("transformer", ".cache") and not os.path.exists(f"{DST}/{name}"):
        os.symlink(f"{SRC}/{name}", f"{DST}/{name}")
idx = json.load(open(f"{SRC}/transformer/diffusion_pytorch_model.safetensors.index.json"))
os.system(f"cp {SRC}/transformer/config.json {DST}/transformer/")
for shard in sorted(set(idx["weight_map"].values())):
    out = {}
    with safe_open(f"{SRC}/transformer/{shard}", "pt") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            out[k] = t.to(torch.bfloat16) if t.is_floating_point() else t
    save_file(out, f"{DST}/transformer/{shard}", metadata={"format": "pt"})
    print(shard, len(out), flush=True)
    del out
json.dump(idx, open(f"{DST}/transformer/diffusion_pytorch_model.safetensors.index.json", "w"))
print("done")
