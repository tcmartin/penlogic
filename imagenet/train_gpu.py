"""Linear softmax classifier trained on the GPU in a very small memory slice (~80 MB plus the CUDA context).

The full weight matrix (46,592 x 1000, float32) and its momentum live in host RAM. Each step samples
C classes and M training images per class, copies only those C weight columns to the GPU, takes one
softmax-over-the-sampled-classes SGD step with momentum, and copies the columns back. Every class is
trained against random other classes, many times, so the result approximates the full softmax while the
GPU never holds more than a sliver of it. Only matrix arithmetic.

usage (through nonneural-lm/jobs/gpu_run.sh):
  train_gpu.py MODEL_DIR NAME PASSES LR [WD] [C] [M] [INIT_NPZ] [FOCAL_GAMMA]
PASSES = how many times, on average, each training image is visited.
After every pass the classifier is saved to MODEL_DIR/<NAME>_passN.npz and scored on the dev split (CPU).
env: CLF_SETS (default: every set named train*), CLF_DEVICE (cuda)"""
import os, sys, time, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline

OUT = "/srv/ai/projects/nonneural-visual/imagenet"; fd = f"{OUT}/feat"
model_dir, name, passes, lr0 = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
wd = float(sys.argv[5]) if len(sys.argv) > 5 else 1e-6
C = int(sys.argv[6]) if len(sys.argv) > 6 else 32
M = int(sys.argv[7]) if len(sys.argv) > 7 else 4
init = sys.argv[8] if len(sys.argv) > 8 and sys.argv[8] != "-" else None
gamma = float(sys.argv[9]) if len(sys.argv) > 9 else 0.0
dev = torch.device(os.environ.get("CLF_DEVICE", "cuda"))
pipeline.GPU_CAP_MB = int(os.environ.get("GPU_CAP_MB", "90")); pipeline.limit_gpu(dev)
torch.set_num_threads(2)
rng = np.random.default_rng(0); torch.manual_seed(0)
P = pipeline.Pipeline(model_dir, "cpu")
ix = np.load(f"{OUT}/index.npz"); reg = json.load(open(f"{fd}/sets.json"))


def open_set(n):
    y = np.load(f"{fd}/{n}_y.npy").astype(np.int64); idx = np.load(f"{fd}/{n}_idx.npy")
    done = np.zeros(294, bool); done[[int(l) for l in open(f"{fd}/{reg[n]}")]] = True
    ok = np.flatnonzero(done[ix["shard"][idx]])
    return np.memmap(f"{fd}/{n}_X.u8", np.uint8, "r", shape=(len(y), P.packed_dim)), y, ok


SETS = os.environ.get("CLF_SETS", ",".join(n for n in sorted(reg) if n.startswith("train"))).split(",")
data = [open_set(n) for n in SETS]
# per class: array of (set, row)
pairs = np.concatenate([np.stack([np.full(len(ok), k), ok, y[ok]], 1) for k, (_, y, ok) in enumerate(data)])
order = np.argsort(pairs[:, 2], kind="stable"); pairs = pairs[order]
starts = np.searchsorted(pairs[:, 2], np.arange(1001))
N = len(pairs)
Xd, yd, okd = open_set("dev"); assert len(okd) == 25000
steps = int(passes * N / (C * M))
print(f"sets {SETS} images {N} steps {steps} C {C} M {M} lr {lr0} wd {wd} init {init} gamma {gamma}", flush=True)


def fetch(sel):
    """sel: (n, 3) array of (set, row, label) -> uint8 codes in the same order."""
    out = np.empty((len(sel), P.packed_dim), np.uint8)
    for k in np.unique(sel[:, 0]):
        m = np.flatnonzero(sel[:, 0] == k); r = sel[m, 1]; o = np.argsort(r)
        out[m[o]] = data[k][0][r[o]]
    return out


mu_path = f"{fd}/mu_{SETS[0]}.npy"            # feature mean of 20k rows of the first set (cached)
if os.path.exists(mu_path):
    MU = torch.from_numpy(np.load(mu_path))
else:
    r0 = np.sort(rng.choice(data[0][2], 20000, replace=False))
    MU = sum(pipeline.unpack(torch.from_numpy(np.asarray(data[0][0][r0[i:i + 2000]])), P.bits, P.qscale, P.dims).sum(0)
             for i in range(0, len(r0), 2000)) / len(r0)
    np.save(mu_path, MU.numpy())
MUd = MU.to(dev)
W = torch.zeros(P.dim, 1000); b = torch.zeros(1000)
if init:
    c = np.load(init); W = torch.from_numpy(c["W"].astype(np.float32)).contiguous(); b = torch.from_numpy(c["b"]) + MU @ W
WT = W.T.contiguous(); del W                          # rows = classes, so a column gather is a row gather
VT = torch.zeros_like(WT); vb = torch.zeros(1000)


def evaluate():
    Wt = WT.T; bb = b - WT @ MU
    t1 = t5 = 0
    for s in range(0, 25000, 1000):
        x = pipeline.unpack(torch.from_numpy(np.asarray(Xd[s:s + 1000])), P.bits, P.qscale, P.dims)
        top = (x @ Wt + bb).topk(5, 1).indices.numpy(); yy = yd[s:s + 1000]
        t1 += (top[:, 0] == yy).sum(); t5 += (top == yy[:, None]).any(1).sum()
    return t1 / 25000, t5 / 25000, Wt.numpy().astype(np.float16), bb.numpy()


t0 = time.time(); per_pass = max(1, int(steps / passes)); losses = []
arangeC = torch.arange(C, device=dev)
for step in range(steps):
    lr = lr0 * 0.5 * (1 + np.cos(np.pi * step / steps))
    cls = np.sort(rng.choice(1000, C, replace=False))
    sel = np.concatenate([pairs[starts[k] + rng.integers(0, starts[k + 1] - starts[k], M)] for k in cls])
    codes = torch.from_numpy(fetch(sel)).to(dev)
    tgt = torch.from_numpy(np.repeat(np.arange(C), M)).to(dev)
    x = pipeline.unpack(codes, P.bits, P.qscale, P.dims).sub_(MUd)
    ci = torch.from_numpy(cls)
    Wc = WT[ci].to(dev); Vc = VT[ci].to(dev); bc = b[ci].to(dev); vc = vb[ci].to(dev)
    s = x @ Wc.T + bc
    p = torch.softmax(s, 1)
    g = p.clone(); g[torch.arange(len(tgt), device=dev), tgt] -= 1
    if gamma > 0:
        wgt = (1 - p[torch.arange(len(tgt), device=dev), tgt]).clamp_min(1e-3) ** gamma
        g *= (wgt / wgt.mean())[:, None]
    g /= len(tgt)
    Vc.mul_(0.9).add_(g.T @ x).add_(Wc, alpha=wd); vc.mul_(0.9).add_(g.sum(0))
    Wc.sub_(lr * Vc); bc.sub_(lr * vc)
    WT[ci] = Wc.cpu(); VT[ci] = Vc.cpu(); b[ci] = bc.cpu(); vb[ci] = vc.cpu()
    if step % 500 == 0:
        losses.append(float(-torch.log(p[torch.arange(len(tgt), device=dev), tgt].clamp_min(1e-12)).mean()))
        print(f"    step {step}/{steps} lr {lr:.2f} sampled-softmax loss {losses[-1]:.4f} {time.time() - t0:.0f}s", flush=True)
    if (step + 1) % per_pass == 0 or step == steps - 1:
        k = (step + 1) // per_pass
        t1, t5, W16, bb = evaluate()
        path = f"{model_dir}/{name}_pass{k}.npz"; np.savez(path, W=W16, b=bb)
        print(f"  pass {k}: DEV top1 {t1:.4f} top5 {t5:.4f} -> {path} ({time.time() - t0:.0f}s)", flush=True)
        with open(f"{OUT}/train_gpu_results.jsonl", "a") as f:
            f.write(json.dumps({"name": name, "pass": k, "passes": passes, "lr": lr0, "wd": wd, "C": C, "M": M, "init": init,
                                "gamma": gamma, "sets": SETS, "images": int(N), "dev_top1": float(t1), "dev_top5": float(t5),
                                "seconds": round(time.time() - t0)}) + "\n")
