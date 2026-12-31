"""Build nnv_gen.py: one self-contained, code-only text-to-image and text-to-video file
(numpy only). It holds the generator tables (fitted on the training prompt pairs) and the table
decoder, all packed as text, one character per number. Then score the file itself on the
held-out prompt pairs and write a short video."""
import importlib.util, json, os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "decode"))
from pack import pack, pack_scales
from prompts import SUBJECTS, SETTINGS
from generator import fit, small, pool, r2, NB
from fit_decoder import psnr

R = "/srv/ai/projects/nonneural-visual/zimage_ref"

TEMPLATE = r'''# Code-only text-to-image/video. No neural network: tables read from Z-Image-Turbo's outputs
# (layouts, texture spectra) and its VAE decoder (linear patch table). numpy only.
import numpy as np
def _t(s,shape,sc):
 b=np.frombuffer(s.encode(),np.uint8);return((b-35.-(b>92)-31.5).reshape(shape))*np.array(sc).reshape((-1,)+(1,)*(len(shape)-1))
SUB={SUB!r}
SET={SET!r}
G={G};NB={NB}
L=_t("{L}",({NL},16*G*G),[{LS}]).reshape({NL},16,G,G)
U=_t("{U}",(16,16),[{US}])
SP=_t("{SP}",(16,NB),[{SPS}])
GA=_t("{GA}",({NG},16),[{GAS}])
DW=_t("{DW}",({DR},192),[{DWS}])
def _words(p):
 p=p.lower();f=lambda ws:max(range(len(ws)),key=lambda k:sum(w in p for w in ws[k].lower().replace(",","").split() if len(w)>2))
 return f(SUB),f(SET)
def _up(z,n):
 c,g,_=z.shape;x=(np.arange(n)+.5)*g/n-.5;i=np.clip(np.floor(x).astype(int),0,g-1);j=np.clip(i+1,0,g-1);w=np.clip(x-i,0,1)
 z=z[:,i]*(1-w)[None,:,None]+z[:,j]*w[None,:,None];return z[:,:,i]*(1-w)+z[:,:,j]*w
def _bins(n):
 r=np.hypot(np.fft.fftfreq(n)[:,None],np.fft.rfftfreq(n)[None])/.5*(NB-1);return np.minimum(np.round(r).astype(int),NB-1)
def latent(prompt,seed=0,n=64,phase=0.,tex=.5):
 i,j=_words(prompt);z=_up(L[-1]+L[i]+L[len(SUB)+j],n)
 a=SP*np.sqrt(np.abs(GA[i]*GA[len(SUB)+j]))[:,None];F=np.fft.rfft2(np.random.default_rng(seed).standard_normal((16,n,n)))/n
 if phase:F=F*np.exp(1j*phase*np.fft.rfftfreq(n)[None,None]*2*np.pi*n/8)
 return z+tex*np.einsum("ck,khw->chw",U,np.fft.irfft2(F*a[:,_bins(n)],s=(n,n)))
def decode(z):
 c,h,w=z.shape;p=np.pad(z,((0,0),(1,1),(1,1)),mode="edge");v=z.reshape(16,-1).T
 x=np.concatenate([np.concatenate([p[:,a:a+h,b:b+w]for a in range(3)for b in range(3)]).reshape(144,-1).T,v*v,abs(v),np.tanh(v),np.ones((h*w,1))],1)@DW
 return((x.reshape(h,w,8,8,3).transpose(0,2,1,3,4).reshape(8*h,8*w,3)+1)*127.5).clip(0,255).astype(np.uint8)
def image(prompt,seed=0):return decode(latent(prompt,seed))
def video(prompt,prompt2=None,frames=16,seed=0):
 a=latent(prompt,seed);b=latent(prompt2 or prompt,seed+1)
 return np.stack([decode((1-t)*a+t*b if prompt2 else latent(prompt,seed,phase=t*4)) for t in np.linspace(0,1,frames)])
'''

def packed(arr, rows_axis_scale=True):
    a = np.asarray(arr, np.float64).reshape(arr.shape[0], -1)
    txt, s = pack(a, axis_scale=1)            # one scale per row
    return txt, pack_scales(s)

if __name__ == "__main__":
    g = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    lat = np.load(f"{R}/lat.npy").astype(np.float32); img = np.load(f"{R}/img.npy", mmap_mode="r"); meta = json.load(open(f"{R}/meta.json"))
    M = fit(lat, meta, g)
    Lall = np.concatenate([M["A"], M["B"], M["mu"][None]])                  # subjects, settings, mean
    GA = np.concatenate([M["gain_s"], M["gain_t"]])
    DW = np.load("/srv/ai/projects/nonneural-visual/vae_flux/table_r1x.npy")
    fill = {}
    for key, arr in (("L", Lall), ("U", M["U"]), ("SP", M["shared"]), ("GA", GA), ("DW", DW)):
        fill[key], fill[key + "S"] = packed(arr)
    src = TEMPLATE
    for k, v in dict(SUB=SUBJECTS, SET=SETTINGS, G=g, NB=NB, NL=len(Lall), NG=len(GA), DR=DW.shape[0], **fill).items():
        src = src.replace("{" + k + "!r}", repr(v)).replace("{" + k + "}", str(v))
    path = os.path.join(HERE, f"nnv_gen_g{g}.py")
    open(path, "w").write(src)
    spec = importlib.util.spec_from_file_location("nnv", path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    te = [k for k, x in enumerate(meta) if x["split"] == "test"]
    ours = np.stack([m.image(meta[k]["prompt"], meta[k]["seed"]) for k in te])
    words_ok = np.mean([m._words(meta[k]["prompt"]) == (meta[k]["subject"], meta[k]["setting"]) for k in range(len(meta))])
    real = np.asarray(img[te]).astype(np.float32)
    s0 = [k for k in te if meta[k]["seed"] == 0]; s1 = [k for k in te if meta[k]["seed"] == 1]
    res = {"file": os.path.basename(path), "bytes": os.path.getsize(path), "grid": g, "prompt_parsing_ok": float(words_ok),
           "rgb32_psnr_vs_real_image": round(psnr(small(ours.astype(np.float32)), small(real)), 2),
           "real_seed0_vs_seed1_rgb32_psnr": round(psnr(small(np.asarray(img[s0]).astype(np.float32)), small(np.asarray(img[s1]).astype(np.float32))), 2)}
    print(json.dumps(res), flush=True)
    os.makedirs("/srv/ai/projects/nonneural-visual/nnv_gen", exist_ok=True)
    np.save("/srv/ai/projects/nonneural-visual/nnv_gen/img.npy", ours)
    json.dump([meta[k] for k in te], open("/srv/ai/projects/nonneural-visual/nnv_gen/meta.json", "w"))
    # pictures: held-out prompts, real model vs this file
    from PIL import Image
    pick = te[::8][:6]
    top = np.concatenate([np.asarray(Image.fromarray(np.asarray(img[k])).resize((192, 192))) for k in pick], 1)
    bot = np.concatenate([np.asarray(Image.fromarray(m.image(meta[k]["prompt"], meta[k]["seed"])).resize((192, 192))) for k in pick], 1)
    Image.fromarray(np.concatenate([top, bot], 0)).save(os.path.join(HERE, f"heldout_real_vs_code_g{g}.png"))
    json.dump({"pictures": [meta[k]["prompt"] for k in pick], **res}, open(os.path.join(HERE, f"nnv_gen_g{g}.json"), "w"), indent=1)
    # a short video: a held-out prompt pair morph, and a drifting-texture clip
    import imageio.v3 as iio
    v1 = m.video("A photo of a red apple in a snowy field.", "A photo of a red apple in a desert at sunset.", frames=24)
    v2 = m.video("A photo of a sailboat with white sails on a sunny beach.", frames=24)
    for name, v in (("morph", v1), ("drift", v2)):
        iio.imwrite(os.path.join(HERE, f"video_{name}_g{g}.mp4"), v, fps=8)
    d = [float(np.abs(np.diff(v.astype(np.float32), axis=0)).mean()) for v in (v1, v2)]
    print(json.dumps({"video_mean_abs_frame_change": d}), flush=True)
