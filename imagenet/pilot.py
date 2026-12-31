"""Pilot on 100 classes (every 10th class) from training shards 0-19, dev images excluded.
Fits PCA + GMM per descriptor block on a separate 8,000-image sample, encodes Fisher vectors,
then scores block combinations with a kernel ridge classifier (sum of linear kernels).

Blocks:
  sift            dense SIFT FV, K_SIFT Gaussians
  color           opponent-colour mean/std FV
  p14_glimmer     raw 14x14 patches projected onto the top-64 subspace of Muse Glimmer's first-layer filters
  p14_pca         same patches, top-64 PCA subspace of the data (weight-free control)
  p14_rand        same patches, random 64-dim subspace (weight-free control)
  p16_qwen / p16_pca   same with Qwen3.5-0.8B's 16x16 filters
usage: pilot.py SIDE KSIFT BLOCKS(comma) TAG"""
import os, sys, time, pickle, numpy as np, torch
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feats, fv

OUT = "/srv/ai/projects/nonneural-visual/imagenet"
BANKS = "/srv/ai/projects/nonneural-visual/banks"
SIDE, KSIFT, BLOCKS, TAG = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3].split(","), sys.argv[4]
feats.SIDE = SIDE
PER_IMG = 120   # descriptors sampled per image for fitting


def raw_desc(block, img):
    if block == "sift":
        return feats.sift(img)
    if block == "color":
        return feats.color(img)
    k = 14 if block.startswith("p14") else 16
    return feats.patches(img, k)


def subspace(block, k):
    """Fixed 3*k*k -> 64 projection for a patch block, or None for data PCA."""
    rng = np.random.default_rng(1)
    if block.endswith("_pca"):
        return None
    if block.endswith("_rand"):
        Q, _ = np.linalg.qr(rng.standard_normal((3 * k * k, 64)))
        return Q.astype(np.float32)
    name = {"p14_glimmer": "glimmer_mmproj", "p16_qwen": "qwen35_08b"}[block]
    F = np.load(f"{BANKS}/{name}.npy").astype(np.float64)       # (F, 3, k, k)
    assert F.shape[1:] == (3, k, k), F.shape
    # our patches are laid out (3, k, k) per position (sliding_window_view gives channel then window)
    F = F.reshape(len(F), -1)
    e, V = np.linalg.eigh(F.T @ F)
    return V[:, ::-1][:, :64].astype(np.float32).copy()


ENC = None
def init(encs=None):
    global ENC
    ENC = encs
    torch.set_num_threads(1)


def sample_job(b):
    img = feats.decode(b)
    rng = np.random.default_rng(len(b))
    out = {}
    for raw in sorted({rawname(b) for b in BLOCKS}):
        D, xy = raw_desc(raw, img)
        n = PER_IMG if raw in ("sift", "color") else 40
        i = rng.choice(len(D), min(n, len(D)), replace=False)
        out[raw] = (D[i].astype(np.float16), xy[i])
    return out


def rawname(b):
    return b.split("_")[0]


def encode_job(b):
    img = feats.decode(b)
    return {blk: ENC[blk].encode(*raw_desc(rawname(blk), img)).astype(np.float16) for blk in BLOCKS}


if __name__ == "__main__":
    t0 = time.time()
    P = pickle.load(open(f"{OUT}/pilot.pkl", "rb"))
    ix = np.load(f"{OUT}/index.npz")
    with Pool(4, initializer=init) as pool:
        S = pool.map(sample_job, [b for _, _, b in P["book"]], chunksize=16)
    print("sampled", round(time.time() - t0), "s", flush=True)
    encs = {}
    for blk in BLOCKS:
        D = np.concatenate([s[rawname(blk)][0] for s in S]).astype(np.float32); XY = np.concatenate([s[rawname(blk)][1] for s in S])
        if blk.startswith("p1"):
            k = 14 if blk.startswith("p14") else 16
            Wsub = subspace(blk, k)
            mu = D.mean(0)
            if Wsub is None:
                mu, W = fv.fit_pca(D, 64)
            else:
                Z = (D - mu) @ Wsub
                _, W2 = fv.fit_pca(Z, 64)            # rotate/whiten within the fixed subspace
                W = Wsub @ W2
        else:
            mu, W = fv.fit_pca(D, 64 if blk == "sift" else 48)
        tmp = fv.FV(mu, W, np.ones(1), np.zeros((1, W.shape[1] + 2)), np.ones((1, W.shape[1] + 2)))
        X = tmp.project(D, XY)
        K = KSIFT if blk == "sift" else 64 if blk.startswith("p1") else 128
        gw, gmu, gvar = fv.fit_gmm(X, K, iters=30)
        encs[blk] = fv.FV(mu, W, gw, gmu, gvar)
        print(blk, "fitted", D.shape, "K", K, round(time.time() - t0), "s", flush=True)
    del S
    with Pool(4, initializer=init, initargs=(encs,)) as pool:
        E = pool.map(encode_job, [b for _, _, b in P["pilot"]], chunksize=16)
    print("encoded", len(E), round(time.time() - t0), "s", flush=True)
    idx = np.array([i for i, _, _ in P["pilot"]]); y = np.array([l for _, l, _ in P["pilot"]]) // 10
    test = (ix["rank"][idx] % 5) == 0
    Ks = {}
    for blk in BLOCKS:
        X = torch.from_numpy(np.stack([e[blk] for e in E]).astype(np.float32))
        Ks[blk] = (X @ X.T).double()
    del E
    tr, te = np.flatnonzero(~test), np.flatnonzero(test)
    Y = torch.from_numpy(np.eye(100)[y[tr]] * 2 - 1)
    def score(Kmat):
        best = None
        for lam in (0.03, 0.1, 0.3, 1.0):
            A = Kmat[np.ix_(tr, tr)] + lam * torch.eye(len(tr), dtype=torch.float64)
            alpha = torch.linalg.solve(A, Y)
            s = Kmat[np.ix_(te, tr)] @ alpha
            top = torch.topk(s, 5, 1).indices.numpy()
            t1 = (top[:, 0] == y[te]).mean(); t5 = (top == y[te][:, None]).any(1).mean()
            if best is None or t1 > best[0]:
                best = (t1, t5, lam)
        return best
    combos = [[b] for b in BLOCKS]
    if "sift" in BLOCKS and "color" in BLOCKS:
        combos.append(["sift", "color"])
        for b in BLOCKS:
            if b.startswith("p1"):
                combos.append(["sift", "color", b])
    with open(f"{OUT}/pilot_results.jsonl", "a") as f:
        for c in combos:
            t1, t5, lam = score(sum(Ks[b] for b in c))
            line = f'{{"tag":"{TAG}","side":{SIDE},"ksift":{KSIFT},"blocks":"{"+".join(c)}","top1":{t1:.4f},"top5":{t5:.4f},"lam":{lam},"ntrain":{len(tr)},"ntest":{len(te)}}}'
            print(line, flush=True); f.write(line + "\n")
    print("done", round(time.time() - t0), "s")
