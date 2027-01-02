"""Softmax (multinomial logistic) linear classifier on all extracted training codes, streamed from disk.

Same model as train_clf.py with CLF_LOSS=softmax, but the codes are never loaded into RAM: blocks of 1,024
consecutive rows are read from the memmaps in random block order (the shards are already shuffled across
classes), so memory stays near 1 GB. Features are centred by a fixed mean (folded into the bias on save).
Optional: warm start from a saved classifier, and focal weighting (1 - p_true)^gamma, a soft form of
hard-example mining that lets easy images count less.

After every epoch the classifier is saved to MODEL_DIR/<name>_epochN.npz and scored on the dev split.

usage: train_full.py MODEL_DIR NAME EPOCHS LR [WD] [INIT_NPZ] [GAMMA]
env: CLF_SETS=train,trainR (default: every set whose name starts with "train"), CLF_THREADS=4"""
import os, sys, time, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline

OUT = "/srv/ai/projects/nonneural-visual/imagenet"
fd = f"{OUT}/feat"
model_dir, name, epochs, lr0 = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
wd = float(sys.argv[5]) if len(sys.argv) > 5 else 1e-6
init = sys.argv[6] if len(sys.argv) > 6 and sys.argv[6] != "-" else None
gamma = float(sys.argv[7]) if len(sys.argv) > 7 else 0.0
torch.set_num_threads(int(os.environ.get("CLF_THREADS", "4")))
torch.manual_seed(0); rng = np.random.default_rng(0)
P = pipeline.Pipeline(model_dir, "cpu")
ix = np.load(f"{OUT}/index.npz")
reg = json.load(open(f"{fd}/sets.json"))
BS = 1024


def open_set(n):
    y = np.load(f"{fd}/{n}_y.npy").astype(np.int64)
    idx = np.load(f"{fd}/{n}_idx.npy")
    done = np.zeros(294, bool); done[[int(l) for l in open(f"{fd}/{reg[n]}")]] = True
    ok = np.flatnonzero(done[ix["shard"][idx]])
    return np.memmap(f"{fd}/{n}_X.u8", np.uint8, "r", shape=(len(y), P.packed_dim)), y, ok


SETS = os.environ.get("CLF_SETS", ",".join(n for n in sorted(reg) if n.startswith("train"))).split(",")
data = [open_set(n) for n in SETS]
blocks = [(k, ok[s:s + BS]) for k, (_, _, ok) in enumerate(data) for s in range(0, len(ok), BS)]
N = sum(len(ok) for _, _, ok in data)
Xd, yd, okd = open_set("dev"); assert len(okd) == len(yd) == 25000
print(f"sets {SETS} images {N} blocks {len(blocks)} epochs {epochs} lr {lr0} wd {wd} gamma {gamma} init {init}", flush=True)


def batch(k, rows):
    X, y, _ = data[k]
    lo, hi = rows[0], rows[-1] + 1                         # read the contiguous span, keep the ok rows
    xb = torch.from_numpy(np.asarray(X[lo:hi]))[torch.from_numpy(rows - lo)]
    return pipeline.unpack(xb, P.bits, P.qscale, P.dims), torch.from_numpy(y[rows])


# feature mean from 20k rows of the first set
r0 = np.sort(rng.choice(data[0][2], 20000, replace=False))
MU = sum(pipeline.unpack(torch.from_numpy(np.asarray(data[0][0][r0[i:i + 2000]])), P.bits, P.qscale, P.dims).sum(0)
         for i in range(0, len(r0), 2000)) / len(r0)

W = torch.zeros(P.dim, 1000); b = torch.zeros(1000)
if init:
    c = np.load(init)
    W = torch.from_numpy(c["W"].astype(np.float32)); b = torch.from_numpy(c["b"]) + MU @ W   # stored bias has mu folded in
mW = torch.zeros_like(W); mb = torch.zeros_like(b)


def evaluate(Wn, bn):
    t1 = t5 = 0; conf = []
    for s in range(0, 25000, 1000):
        x = pipeline.unpack(torch.from_numpy(np.asarray(Xd[s:s + 1000])), P.bits, P.qscale, P.dims)
        top = (x @ Wn + bn).topk(5, 1).indices.numpy(); yy = yd[s:s + 1000]
        t1 += (top[:, 0] == yy).sum(); t5 += (top == yy[:, None]).any(1).sum(); conf.append(top[:, 0])
    return t1 / 25000, t5 / 25000, np.concatenate(conf)


steps = epochs * len(blocks); step = 0; t0 = time.time(); losses = []
for ep in range(epochs):
    for bi in rng.permutation(len(blocks)):
        lr = lr0 * 0.5 * (1 + np.cos(np.pi * step / steps))
        xb, yb = batch(*blocks[bi]); xb -= MU
        s = xb @ W + b
        p = torch.softmax(s, 1)
        g = p.clone(); g[torch.arange(len(yb)), yb] -= 1
        if gamma > 0:
            wgt = (1 - p[torch.arange(len(yb)), yb]).clamp_min(1e-3) ** gamma
            g *= (wgt / wgt.mean())[:, None]
        g /= len(yb)
        mW.mul_(0.9).add_(xb.T @ g).add_(W, alpha=wd)
        mb.mul_(0.9).add_(g.sum(0))
        W.sub_(lr * mW); b.sub_(lr * mb)
        if step % 50 == 0:
            losses.append(float(-torch.log(p[torch.arange(len(yb)), yb].clamp_min(1e-12)).mean()))
            print(f"    step {step}/{steps} lr {lr:.2f} loss {losses[-1]:.4f} {time.time() - t0:.0f}s", flush=True)
        step += 1
    W16 = W.numpy().astype(np.float16); bf = (b - MU @ W).numpy()
    path = f"{model_dir}/{name}_epoch{ep}.npz"
    np.savez(path, W=W16, b=bf)
    t1, t5, pred = evaluate(torch.from_numpy(W16.astype(np.float32)), torch.from_numpy(bf))
    np.save(f"{OUT}/{name}_epoch{ep}_devpred.npy", pred)
    print(f"  epoch {ep}: DEV top1 {t1:.4f} top5 {t5:.4f} -> {path} ({time.time() - t0:.0f}s)", flush=True)
    with open(f"{OUT}/train_full_results.jsonl", "a") as f:
        f.write(json.dumps({"name": name, "epoch": ep, "epochs": epochs, "lr": lr0, "wd": wd, "gamma": gamma, "init": init,
                            "sets": SETS, "images": int(N), "dev_top1": float(t1), "dev_top5": float(t5)}) + "\n")
