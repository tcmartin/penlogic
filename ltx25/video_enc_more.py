"""More video training data, encoder only (a probe on CPU, logged): encode the LTX-2 study's training clips that
video_ref.py did not decode. The training target for these clips is the original video (the real 2.5 decoder
reproduces it at about 30 dB, far closer than any code decoder gets). Saves $D/v25_more_lat.npy + index."""
import sys, os, json, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from video_ref import cva, load_file, safe_open, VV, S, D
cfg = json.loads(safe_open(VV, "pt").metadata()["config"])["vae"]
vae = cva.VideoVAE(version=2, config=cfg)
vae.load_state_dict({k: v.float() for k, v in load_file(VV).items() if k.startswith(("encoder", "per_channel"))}, strict=False)
vae = vae.float().eval(); del vae.decoder
if len(sys.argv) > 1 and sys.argv[1] == "new":
    V = np.load(f"{D}/v25_new_vid.npy", mmap_mode="r"); idx = list(range(len(V))); fl = f"{D}/v25_new_lat.npy"
else:
    done = set(json.load(open(f"{D}/v25_train_idx.json"))); V = np.load(f"{S}/train_vid.npy", mmap_mode="r")
    idx = [i for i in range(len(V)) if i not in done]; json.dump(idx, open(f"{D}/v25_more_idx.json", "w"))
    fl = f"{D}/v25_more_lat.npy"
lat = np.lib.format.open_memmap(fl, "w+" if not os.path.exists(fl) else "r+", np.float16, (len(idx), 128, 3, 8, 8))
with torch.no_grad():
    for j, i in enumerate(idx):
        if np.abs(lat[j]).sum() > 0: continue
        t = time.time(); x = torch.from_numpy(np.array(V[i])).float().permute(3, 0, 1, 2)[None] / 127.5 - 1
        lat[j] = vae.encode(x)[0].numpy().astype(np.float16); lat.flush()
        print(j, i, f"{time.time()-t:.1f}s", flush=True)
print("VENC_DONE", len(idx))
