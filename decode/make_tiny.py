"""Write a self-contained, code-only decoder file (numpy only) with the table packed as text,
then score that exact file on the held-out latents against the real VAE's output."""
import importlib.util, json, os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pack import pack, pack_scales
from fit_decoder import psnr

D = "/srv/ai/projects/nonneural-visual/vae_flux"
HERE = os.path.dirname(os.path.abspath(__file__))

TEMPLATE_R0 = '''import numpy as np
T="{T}"
S=np.array([{S}])
def decode(z):
 W=(np.frombuffer(T.encode(),np.uint8)-35.-(np.frombuffer(T.encode(),np.uint8)>92)-31.5).reshape(17,192)*S[:,None]
 c,h,w=z.shape;x=np.concatenate([z.reshape(16,-1).T,np.ones((h*w,1))],1)@W
 return((x.reshape(h,w,8,8,3).transpose(0,2,1,3,4).reshape(8*h,8*w,3)+1)*127.5).clip(0,255).astype(np.uint8)
'''

TEMPLATE_R1X = '''import numpy as np
T="{T}"
S=np.array([{S}])
def decode(z):
 b=np.frombuffer(T.encode(),np.uint8);W=(b-35.-(b>92)-31.5).reshape(-1,192)*S[:,None]
 c,h,w=z.shape;p=np.pad(z,((0,0),(1,1),(1,1)),mode="edge")
 x=np.concatenate([p[:,a:a+h,b:b+w]for a in range(3)for b in range(3)]).reshape(144,-1).T
 v=z.reshape(16,-1).T;x=np.concatenate([x,v*v,abs(v),np.tanh(v),np.ones((h*w,1))],1)@W
 return((x.reshape(h,w,8,8,3).transpose(0,2,1,3,4).reshape(8*h,8*w,3)+1)*127.5).clip(0,255).astype(np.uint8)
'''

def build(name, W, template):
    txt, s = pack(W, axis_scale=1)                       # one scale per input row
    src = template.format(T=txt, S=pack_scales(s))
    path = f"{HERE}/tiny_{name}.py"
    open(path, "w").write(src)
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return path, m

if __name__ == "__main__":
    Zva = np.load(f"{D}/val_lat.npy").astype(np.float32); Rva = np.load(f"{D}/val_rec.npy")
    res = []
    for name, tab, tpl in (("decoder_r0", "table_r0.npy", TEMPLATE_R0), ("decoder_r1x", "table_r1x.npy", TEMPLATE_R1X)):
        path, m = build(name, np.load(f"{D}/{tab}"), tpl)
        out = np.stack([m.decode(z) for z in Zva])
        r = {"file": os.path.basename(path), "bytes": os.path.getsize(path), "psnr_vs_vae": round(psnr(out, Rva), 2)}
        res.append(r); print(json.dumps(r), flush=True)
    json.dump(res, open(f"{HERE}/tiny_results.json", "w"), indent=1)
