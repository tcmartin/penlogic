"""Round 7 on video: explicit nonlinear features, which cut the audio decoder's error by a fifth. The latent inputs of
the still table and of the 3-frame block table get the squares (and, separately, the absolute values) of the centre
voxel's 128 numbers added. Training: 66 clips (24 decoded + 42 encoded-only); held-out: 21 clips."""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import video_motion as vm
from video_motion import psnr, motion_snr, Y_of, unY, tou8, F, P, D
S = "/srv/ai/projects/nonneural-visual/vae_ltx2"
src = open(os.path.join(os.path.dirname(__file__), "video_motion6.py")).read()
exec(src[src.index("def load_train():"):src.index("t00 = time.time()")] if "t00 = time.time()" in src[src.index("def load_train():"):] else "")
t00 = time.time(); res = {}
Ztr, Rtr = load_train()
Zva = np.load(f"{D}/v25_val_lat.npy").astype(np.float32); Rva = np.load(f"{D}/v25_val_rec.npy"); k = Rva.reshape(len(Rva), -1).any(1); Zva, Rva = Zva[k], Rva[k]
base_X = vm.X_of
def make_X(extra):
    def X_of(Z, t, taps):
        X = base_X(Z, t, taps); c = Z[:, :, t].transpose(0, 2, 3, 1).astype(np.float64)
        add = [c ** 2] if extra == "sq" else [np.abs(c)] if extra == "abs" else [c ** 2, np.abs(c)]
        return np.concatenate([X[..., :-1]] + add + [X[..., -1:]], -1)
    return X_of
def sc(name, out):
    o = tou8(out); res[name] = dict(psnr=round(float(psnr(o, Rva)), 2), motion_snr=round(motion_snr(o, Rva), 2))
    print(name, res[name], f"{time.time()-t00:.0f}s", flush=True); json.dump(res, open(f"{D}/video_motion7.json", "w"), indent=1)
for extra in ("sq", "abs", "sq+abs"):
    vm.X_of = make_X(extra)
    for name, taps, still in [("still", [0], True), ("t-1..1", [-1, 0, 1], False)]:
        W0, _ = vm.fit(Ztr, Rtr, taps, [0], lam=1e-2); W1, _ = vm.fit(Ztr, Rtr, taps, [1, 2], still, lam=1e-2)
        sc(f"{name}+{extra}", vm.decode(Zva, W0, W1, taps, still))
print("MOTION7_DONE")
