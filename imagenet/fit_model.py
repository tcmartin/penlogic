"""Fit the frozen tables: PCA + diagonal GMM per descriptor block, from the 8,000-image codebook sample
(training shards 0-19, dev images excluded). Writes MODEL_DIR/config.json and enc_<block>.npz.
usage: fit_model.py MODEL_DIR DEVICE SIDE(unused, fixed shapes) KSIFT KCOLOR BITS QSCALE"""
import json, os, sys, time, pickle, numpy as np, torch
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feats, fv, tfeats, pipeline

OUT = "/srv/ai/projects/nonneural-visual/imagenet"
model_dir, device = sys.argv[1], sys.argv[2]
side, ksift, kcolor, bits, qscale = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), float(sys.argv[7])
PER_IMG = 120
DIMS = {"sift": 64, "color": 48}
KS = {"sift": ksift, "color": kcolor}

def sample_cpu(b):
    """CPU path: numpy/OpenCV descriptors (same definitions as tfeats), PER_IMG random ones per block."""
    d = pipeline.worker_decode(b)
    if d is None:
        return None
    img = d[1].astype(np.float32) / 255.0
    rng = np.random.default_rng(len(b))
    out = {}
    for blk, f in (("sift", feats.sift), ("color", feats.color)):
        D, xy = f(img)
        i = rng.choice(len(D), min(PER_IMG, len(D)), replace=False)
        out[blk] = (D[i], xy[i])
    return out


if __name__ == "__main__":
    t0 = time.time()
    os.makedirs(model_dir, exist_ok=False)
    feats.SIDE = side
    dev = torch.device(device)
    pipeline.limit_gpu(device)
    book = pickle.load(open(f"{OUT}/pilot.pkl", "rb"))["book"]
    S = {b: ([], []) for b in DIMS}
    g = torch.Generator().manual_seed(0)
    if device == "cpu":
        with Pool(4, initializer=pipeline.worker_init) as pool:
            for o in pool.imap(sample_cpu, [b for _, _, b in book], chunksize=16):
                if o is not None:
                    for blk in DIMS:
                        S[blk][0].append(o[blk][0]); S[blk][1].append(o[blk][1])
        dec, groups = [], {}
    else:
      with Pool(4, initializer=pipeline.worker_init) as pool:
        dec = [d for d in pool.map(pipeline.worker_decode, [b for _, _, b in book], chunksize=16) if d is not None]
    print("decoded", len(dec), round(time.time() - t0), "s", flush=True)
    groups = {}
    for k, a in dec:
        groups.setdefault(k, []).append(a)
    with torch.no_grad():
        for k, arrs in groups.items():
            for s0 in range(0, len(arrs), 8):
                img = tfeats.to_tensor(np.stack(arrs[s0:s0 + 8]), dev)
                for blk, f in pipeline.DESC.items():
                    D, xy = f(img)
                    for j in range(len(D)):
                        i = torch.randperm(D.shape[1], generator=g)[:PER_IMG].to(dev)
                        S[blk][0].append(D[j, i].cpu().numpy()); S[blk][1].append(xy[i].cpu().numpy())
    del dec, groups
    del book
    print("sampled", round(time.time() - t0), "s", flush=True)
    for blk in DIMS:
        D = np.concatenate(S[blk][0]); XY = np.concatenate(S[blk][1])
        mu, W = fv.fit_pca(D, DIMS[blk])
        tmp = fv.FV(mu, W, np.ones(1), np.zeros((1, W.shape[1] + 2)), np.ones((1, W.shape[1] + 2)))
        gw, gmu, gvar = fv.fit_gmm(tmp.project(D, XY), KS[blk], iters=40, device=device)
        fv.FV(mu, W, gw, gmu, gvar).save(f"{model_dir}/enc_{blk}.npz")
        print(blk, "fitted", D.shape, round(time.time() - t0), "s", flush=True)
    json.dump({"blocks": list(DIMS), "bits": bits, "qscale": qscale, "shapes": feats.SHAPES,
               "step": tfeats.STEP, "sift_cells": list(tfeats.CELLS), "ksift": ksift, "kcolor": kcolor},
              open(f"{model_dir}/config.json", "w"), indent=1)
    print("done", round(time.time() - t0), "s")
