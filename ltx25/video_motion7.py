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
        if extra in ("sq", "abs", "sq+abs"):
            add = [c ** 2] if extra == "sq" else [np.abs(c)] if extra == "abs" else [c ** 2, np.abs(c)]
        elif extra == "abs3":          # |z| of every temporal tap
            T = Z.shape[2]; add = [np.abs(Z[:, :, min(max(t + d, 0), T - 1)].transpose(0, 2, 3, 1).astype(np.float64)) for d in taps]
        elif extra == "hinge5":        # piecewise-linear per number: hinges at 0, +-0.75, +-1.5 on the centre voxel
            add = [np.maximum(c - h, 0) for h in (0.0, 0.75, 1.5)] + [np.maximum(-c - h, 0) for h in (0.75, 1.5)]
        elif extra == "hinge9":        # finer: hinges at 0, +-0.5, +-1, +-1.5, +-2 on the centre voxel
            add = [np.maximum(c - h, 0) for h in (0.0, 0.5, 1.0, 1.5, 2.0)] + [np.maximum(-c - h, 0) for h in (0.5, 1.0, 1.5, 2.0)]
        elif extra == "hinge5all":     # hinge5 on all three temporal taps
            T = Z.shape[2]; add = []
            for d in taps:
                cc = Z[:, :, min(max(t + d, 0), T - 1)].transpose(0, 2, 3, 1).astype(np.float64)
                add += [np.maximum(cc - h, 0) for h in (0.0, 0.75, 1.5)] + [np.maximum(-cc - h, 0) for h in (0.75, 1.5)]
        elif extra == "hinge5+abs3":
            T = Z.shape[2]; add = [np.maximum(c - h, 0) for h in (0.0, 0.75, 1.5)] + [np.maximum(-c - h, 0) for h in (0.75, 1.5)]
            add += [np.abs(Z[:, :, min(max(t + d, 0), T - 1)].transpose(0, 2, 3, 1).astype(np.float64)) for d in taps if d != 0]
        return np.concatenate([X[..., :-1]] + add + [X[..., -1:]], -1)
    return X_of
def sc(name, out):
    o = tou8(out); res[name] = dict(psnr=round(float(psnr(o, Rva)), 2), motion_snr=round(motion_snr(o, Rva), 2))
    print(name, res[name], f"{time.time()-t00:.0f}s", flush=True); json.dump(res, open(f"{D}/{os.environ.get('OUT', 'video_motion7')}.json", "w"), indent=1)
for extra in os.environ.get("EXTRAS", "sq,abs,sq+abs").split(","):
    vm.X_of = make_X(extra)
    for name, taps, still in ([("still", [0], True), ("t-1..1", [-1, 0, 1], False)] if not os.environ.get("ONLY3") else [("t-1..1", [-1, 0, 1], False)]):
        for lam in [float(x) for x in os.environ.get("LAMS", "1e-2").split(",")]:
            W0, _ = vm.fit(Ztr, Rtr, taps, [0], lam=lam); W1, _ = vm.fit(Ztr, Rtr, taps, [1, 2], still, lam=lam)
            sc(f"{name}+{extra}" + (f"_lam{lam}" if "LAMS" in os.environ else ""), vm.decode(Zva, W0, W1, taps, still))
print("MOTION7_DONE")
