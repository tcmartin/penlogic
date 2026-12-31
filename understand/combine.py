"""Combine feature sets (hand-written, k-means words, weight-derived filter bank) in one ridge
classifier: a weighted sum of per-set linear kernels, weights and ridge strength chosen on a
held-out fifth of the training images only. Reports Imagenette val top-1 and top-5."""
import itertools, json, sys, numpy as np

SETS = {"hand": "/home/trevor/Projects/Research/nonneural-vision/features_imagenette.npz",
        "kmeans": "/home/trevor/Projects/Research/nonneural-visual/understand/features_kmeans1600.npz",
        "qwen_bank": "/home/trevor/Projects/Research/nonneural-vision/features_qwen.npz"}

def kernels(path):
    d = np.load(path)
    Xtr = d["Xtr"].astype(np.float32); mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr = (Xtr - mu) / sd; Xva = (d["Xva"].astype(np.float32) - mu) / sd
    dim = Xtr.shape[1]
    return (Xtr @ Xtr.T) / dim, (Xva @ Xtr.T) / dim, d["ytr"].astype(int), d["yva"].astype(int)

if __name__ == "__main__":
    names = sys.argv[1].split(",")
    K, V = {}, {}
    for n in names:
        K[n], V[n], ytr, yva = kernels(SETS[n]); print("loaded", n, flush=True)
    Y = np.eye(10)[ytr] * 2 - 1
    rng = np.random.default_rng(0); idx = rng.permutation(len(ytr)); cut = len(idx) // 5
    ho, tr = idx[:cut], idx[cut:]
    grid = [w for w in itertools.product((0, 0.5, 1), repeat=len(names)) if max(w) == 1]
    best = (-1, None, None)
    for w in grid:
        Kc = sum(wi * K[n] for wi, n in zip(w, names))
        e, U = np.linalg.eigh(Kc[np.ix_(tr, tr)].astype(np.float64)); UY = U.T @ Y[tr]
        for lam in (0.01, 0.03, 0.1, 0.3, 1, 3):
            a = U @ (UY / (e + lam * len(tr) / 1000)[:, None])
            acc = float(((Kc[np.ix_(ho, tr)] @ a).argmax(1) == ytr[ho]).mean())
            if acc > best[0]:
                best = (acc, w, lam)
    acc, w, lam = best
    Kc = sum(wi * K[n] for wi, n in zip(w, names)); Vc = sum(wi * V[n] for wi, n in zip(w, names))
    e, U = np.linalg.eigh(Kc.astype(np.float64))
    a = U @ ((U.T @ Y) / (e + lam * len(tr) / 1000)[:, None])
    S = Vc @ a
    top1 = float((S.argmax(1) == yva).mean()); top5 = float((np.argsort(-S, 1)[:, :5] == yva[:, None]).any(1).mean())
    r = {"sets": names, "weights": w, "ridge": lam, "holdout_acc": round(acc, 4), "val_top1": round(top1, 4), "val_top5": round(top5, 4)}
    print(json.dumps(r), flush=True)
    np.save(f"/srv/ai/projects/nonneural-visual/cache/scores_combo_{'_'.join(names)}.npy", S.astype(np.float32))
    with open("/home/trevor/Projects/Research/nonneural-visual/understand/combine_results.jsonl", "a") as f:
        f.write(json.dumps(r) + "\n")
