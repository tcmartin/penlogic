"""One-vs-rest logistic regression (linear classifiers, as in Sanchez et al. 2013 who used one-vs-rest
linear SVMs) on the packed Fisher vector codes, trained by minibatch SGD on the GPU through
nonneural-lm/jobs/gpu_run.sh. Only matrix arithmetic.

The GPU is shared: beside Glimmer gpu_run.sh leaves about 360-400 MB, of which the CUDA context takes ~300 MB.
So classes are trained in groups of GROUP (independent binary problems), each group making its own passes
over the codes, which stay in host memory and stream to the GPU in small blocks.

usage: train_clf.py MODEL_DIR MODE [wd] [epochs] [lr] [pos_weight]
  MODE=tune  : train on training ranks >= 45, report top-1/top-5 on ranks 25-44 (held-out TRAINING images)
  MODE=final : train on all extracted training images, write MODEL_DIR/classifier.npz and score the dev split
               (dev is the tuning split: with softmax it is also scored after every epoch)."""
import os, sys, time, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline

OUT = "/srv/ai/projects/nonneural-visual/imagenet"
model_dir, mode = sys.argv[1], sys.argv[2]
wd = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-5
epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 8
lr0 = float(sys.argv[5]) if len(sys.argv) > 5 else 4.0
posw = float(sys.argv[6]) if len(sys.argv) > 6 else 1.0
LOSS = os.environ.get("CLF_LOSS", "ovr")                 # ovr (one-vs-rest logistic) or softmax
GROUP = int(os.environ.get("CLF_GROUP", "1000" if LOSS == "softmax" else "50"))
assert LOSS == "ovr" or GROUP == 1000
CLASSES = int(os.environ.get("CLF_CLASSES", "1000"))     # <1000 only for quick speed tests
BS = int(os.environ.get("CLF_BS", "64")); BLOCK = max(256, BS * 4)   # minibatch rows; rows moved to the device at a time
P = pipeline.Pipeline(model_dir, "cpu")
fd = f"{OUT}/feat"
dev = torch.device(os.environ.get("CLF_DEVICE", "cuda"))     # cpu only for code tests
pipeline.limit_gpu(dev)
torch.set_num_threads(4)
torch.manual_seed(0); np.random.seed(0)
ix = np.load(f"{OUT}/index.npz")
reg = json.load(open(f"{fd}/sets.json"))


def load(name):
    """Packed codes of one set (read into RAM), restricted to rows whose shard has finished extracting."""
    y = np.load(f"{fd}/{name}_y.npy").astype(np.int64)
    idx = np.load(f"{fd}/{name}_idx.npy")
    done = np.zeros(294, bool); done[[int(l) for l in open(f"{fd}/{reg[name]}")]] = True
    ok = np.flatnonzero(done[ix["shard"][idx]])
    X = np.memmap(f"{fd}/{name}_X.u8", np.uint8, "r", shape=(len(y), P.packed_dim))
    return np.ascontiguousarray(X[ok]), y[ok], idx[ok]


SETS = os.environ.get("CLF_SETS", ",".join(n for n in sorted(reg) if n.startswith("train"))).split(",")
sets = [load(n) for n in SETS]
X = np.concatenate([s[0] for s in sets]); y = np.concatenate([s[1] for s in sets]); idx = np.concatenate([s[2] for s in sets])
del sets
rank = ix["rank"][idx]
if mode == "tune":
    fit, hold = np.flatnonzero(rank >= 45), np.flatnonzero(rank < 45)
else:
    fit, hold = np.arange(len(y)), None
fit = fit[np.random.permutation(len(fit))]          # shuffle once; epochs visit blocks in random order
fit = fit[:int(os.environ.get("CLF_MAXFIT", len(fit)))]   # only for code tests
yf = y[fit]
print(f"sets {SETS} fit {len(fit)} hold {0 if hold is None else len(hold)} dim {P.dim} wd {wd} epochs {epochs} lr {lr0} posw {posw} group {GROUP}", flush=True)


# centre the features (mean of 20k training rows); folded into the bias when saving: (x - mu) W + b = x W + (b - mu W)
_mr = np.sort(np.random.default_rng(1).choice(fit, min(20000, len(fit)), replace=False))
MU = torch.cat([pipeline.unpack(torch.from_numpy(X[_mr[i:i + 2000]]), P.bits, P.qscale, P.dims).sum(0, keepdim=True)
                for i in range(0, len(_mr), 2000)]).sum(0) / len(_mr)
MU_d = MU.to(dev)


def gpu_blocks(rows, shuffle):
    """Minibatches of unpacked codes for X[rows] (rows already shuffled once), blocks in random order."""
    nb = (len(rows) + BLOCK - 1) // BLOCK
    order = np.random.permutation(nb) if shuffle else np.arange(nb)
    for k in order:
        r = rows[k * BLOCK:(k + 1) * BLOCK]
        xb = torch.from_numpy(X[r]).to(dev)
        yb = torch.from_numpy(y[r]).to(dev)
        for i in range(0, len(yb), BS):
            yield pipeline.unpack(xb[i:i + BS], P.bits, P.qscale, P.dims) - MU_d, yb[i:i + BS]


def evaluate(Xs, ys, Wn, bn):
    """Scores on the CPU with float32 weights, as score.py does."""
    Wt = torch.from_numpy(Wn); bt = torch.from_numpy(bn)
    t1 = t5 = 0
    for s in range(0, len(ys), 1024):
        x = pipeline.unpack(torch.from_numpy(Xs[s:s + 1024]), P.bits, P.qscale, P.dims)
        top = (x @ Wt + bt).topk(5, 1).indices.numpy()
        yy = ys[s:s + 1024]
        t1 += (top[:, 0] == yy).sum(); t5 += (top == yy[:, None]).any(1).sum()
    return t1 / len(ys), t5 / len(ys)


DEV = load("dev") if mode == "final" else None
W_all = np.zeros((P.dim, 1000), np.float32); b_all = np.full(1000, -50.0, np.float32)
t0 = time.time()
steps = epochs * ((len(yf) + BS - 1) // BS)
for c0 in range(0, CLASSES, GROUP):
    C = min(GROUP, 1000 - c0)
    W = torch.zeros(P.dim, C, device=dev)
    b = torch.zeros(C, device=dev) if LOSS == "softmax" else torch.full((C,), -np.log(999.0), device=dev)
    mW = torch.zeros_like(W); mb = torch.zeros_like(b)
    cls = torch.arange(c0, c0 + C, device=dev)
    step = 0; losses = []
    for ep in range(epochs):
        for xb, yb in gpu_blocks(fit, True):
            lr = lr0 * 0.5 * (1 + np.cos(np.pi * step / steps))
            s = xb @ W + b
            t = (yb[:, None] == cls[None]).float()
            if LOSS == "softmax":
                g = (torch.softmax(s, 1) - t) / len(yb)
            else:
                g = (torch.sigmoid(s) - t) * (1 + (posw - 1) * t) / len(yb)   # d(weighted BCE)/ds
            mW.mul_(0.9).add_(xb.T @ g).add_(W, alpha=wd)
            mb.mul_(0.9).add_(g.sum(0))
            W.sub_(lr * mW); b.sub_(lr * mb)
            if step % 25 == 0:
                losses.append(torch.nn.functional.cross_entropy(s, yb - c0).item() if LOSS == "softmax" else
                              torch.nn.functional.binary_cross_entropy_with_logits(s, t).item() * C)
                if GROUP == 1000:
                    print(f"    step {step}/{steps} lr {lr:.3f} loss {losses[-1]:.4f} {time.time() - t0:.0f}s", flush=True)
            step += 1
        if GROUP == 1000 and ep < epochs - 1:
            W_all[:] = W.cpu().numpy(); b_all[:] = (b - MU_d @ W).cpu().numpy()
            if hold is not None:
                r = evaluate(X[hold], y[hold], W_all, b_all); what = "holdout"
            else:
                np.savez(f"{model_dir}/classifier_epoch{ep}.npz", W=W_all.astype(np.float16), b=b_all)
                r = evaluate(DEV[0], DEV[1], W_all.astype(np.float16).astype(np.float32), b_all); what = "dev"
            print(f"  epoch {ep} loss {np.mean(losses[-5:]):.4f} {what} top1/top5 %.4f %.4f  {time.time() - t0:.0f}s" % r, flush=True)
    W_all[:, c0:c0 + C] = W.cpu().numpy(); b_all[c0:c0 + C] = (b - MU_d @ W).cpu().numpy()
    print(f"classes {c0}-{c0 + C - 1}: loss first {losses[0]:.4f} last {losses[-1]:.4f}, {time.time() - t0:.0f}s", flush=True)
    del W, mW, b, mb


if mode == "tune":
    hm = np.isin(y[hold], np.arange(CLASSES))
    t1, t5 = evaluate(X[hold][hm], y[hold][hm], W_all, b_all)
    print(f"HOLDOUT top1 {t1:.4f} top5 {t5:.4f} (classes {CLASSES})", flush=True)
    with open(f"{OUT}/tune_results.jsonl", "a") as f:
        f.write(json.dumps({"model": model_dir, "loss": LOSS, "wd": wd, "epochs": epochs, "lr": lr0, "posw": posw, "fit": int(len(fit)),
                            "classes": CLASSES, "top1": float(t1), "top5": float(t5), "seconds": round(time.time() - t0)}) + "\n")
else:
    W16 = W_all.astype(np.float16)
    np.savez(f"{model_dir}/classifier.npz", W=W16, b=b_all)
    json.dump({"loss": LOSS, "wd": wd, "epochs": epochs, "lr": lr0, "pos_weight": posw, "train_images": int(len(fit))},
              open(f"{model_dir}/train_settings.json", "w"))
    Xd, yd, _ = DEV
    assert len(yd) == 25000, "dev extraction unfinished"
    t1, t5 = evaluate(Xd, yd, W16.astype(np.float32), b_all)
    print(f"DEV top1 {t1:.4f} top5 {t5:.4f} ({len(yd)} images)", flush=True)
    json.dump({"dev_top1": float(t1), "dev_top5": float(t5), "n": int(len(yd))}, open(f"{model_dir}/dev_score.json", "w"))
