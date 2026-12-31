"""Tiny decoders read from the VAE weights (weights_vae.py): the RGB pattern each latent channel
paints along the decoder's straight-through path, cut to the own 8x8 block (radius 0) or the 3x3
block neighbourhood (radius 1). Only 17 numbers (16 channel gains + 1 bias) come from data.
Written as self-contained numpy files with the table packed as text, then scored."""
import importlib.util, json, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from weights_vae import fit_gains
from make_tiny import build, TEMPLATE_R0
from fit_decoder import psnr

D = "/srv/ai/projects/nonneural-visual/vae_flux"

TEMPLATE_R1 = '''import numpy as np
T="{T}"
S=np.array([{S}])
def decode(z):
 b=np.frombuffer(T.encode(),np.uint8);W=(b-35.-(b>92)-31.5).reshape(-1,192)*S[:,None]
 c,h,w=z.shape;p=np.pad(z,((0,0),(1,1),(1,1)),mode="edge")
 x=np.concatenate([p[:,a:a+h,b:b+w]for a in range(3)for b in range(3)]).reshape(144,-1).T
 x=np.concatenate([x,np.ones((h*w,1))],1)@W
 return((x.reshape(h,w,8,8,3).transpose(0,2,1,3,4).reshape(8*h,8*w,3)+1)*127.5).clip(0,255).astype(np.uint8)
'''

def table_from_patterns(pats, g, r):
    """pats (16,3,K,K) centred; returns rows (dy,dx,c)+bias -> 8x8x3 patch of the centre pixel."""
    m = pats.shape[-1] // 2
    rows = []
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            # latent at offset (dy-r, dx-r) from the centre paints the centre patch with its pattern shifted back
            oy, ox = m - 4 - (dy - r) * 8, m - 4 - (dx - r) * 8
            blk = pats[:, :, oy:oy + 8, ox:ox + 8] * g[:16, None, None, None]     # (16,3,8,8)
            rows.append(blk.transpose(0, 2, 3, 1).reshape(16, 192))
    T = np.concatenate(rows + [np.full((1, 192), g[16])], 0)
    return T.astype(np.float32)

if __name__ == "__main__":
    beta = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
    pats = torch.from_numpy(np.load(f"{D}/weight_patterns_beta{beta}.npy"))
    Ztr = np.load(f"{D}/train_lat.npy")[:200].astype(np.float32); Rtr = np.load(f"{D}/train_rec.npy", mmap_mode="r")[:200]
    Zva = np.load(f"{D}/val_lat.npy").astype(np.float32); Rva = np.load(f"{D}/val_rec.npy")
    res = []
    for r, tpl in ((0, TEMPLATE_R0), (1, TEMPLATE_R1)):
        k = 8 * (2 * r + 1); m = pats.shape[-1] // 2
        crop = torch.zeros_like(pats); crop[:, :, m - k // 2:m + k // 2, m - k // 2:m + k // 2] = pats[:, :, m - k // 2:m + k // 2, m - k // 2:m + k // 2]
        g = fit_gains(Ztr, Rtr, crop)                        # 17 numbers from data
        T = table_from_patterns(pats.numpy(), g, r)
        path, mod = build(f"wdecoder_r{r}_beta{beta}", T, tpl)
        out = np.stack([mod.decode(z) for z in Zva])
        row = {"file": os.path.basename(path), "bytes": os.path.getsize(path), "radius": r, "beta": beta,
               "numbers_from_data": 17, "psnr_vs_vae": round(psnr(out, Rva), 2)}
        res.append(row); print(json.dumps(row), flush=True)
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"tiny_w_beta{beta}.json"), "w"), indent=1)
