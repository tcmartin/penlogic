"""Linear softmax classifier trained on the GPU in a very small memory slice (~80 MB plus the CUDA context).

The full weight matrix (46,592 x 1000, float32) and its momentum live in host RAM. The training codes are
read in blocks of 4,096 consecutive rows; the classes present in a block are split into random groups of C,
and each group's images make one step: only those C weight columns go to the GPU, one softmax-over-the-group
SGD step with momentum is taken, and the columns are copied back. Every class is
trained against random other classes, many times, so the result approximates the full softmax while the
GPU never holds more than a sliver of it. Only matrix arithmetic.

usage (through nonneural-lm/jobs/gpu_run.sh):
  train_gpu.py MODEL_DIR NAME PASSES LR [WD] [C] [M(unused)] [INIT_NPZ] [FOCAL_GAMMA]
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
N = sum(len(ok) for _, _, ok in data)
Xd, yd, okd = open_set("dev"); assert len(okd) == 25000
print(f"sets {SETS} images {N} C {C} lr {lr0} wd {wd} init {init} gamma {gamma}", flush=True)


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


BLOCKR = 4096
ROWCHUNK = int(os.environ.get("CLF_ROWCHUNK", "256"))
blocks = [(k, ok[s0:s0 + BLOCKR]) for k, (_, _, ok) in enumerate(data) for s0 in range(0, len(ok), BLOCKR)]


def pass_batches():
    """One pass over every training image. Blocks of 4,096 consecutive rows are read in random order
    (sequential disk reads); inside a block the classes present are split into random groups of C,
    and each group's images form one step: a softmax over those C classes."""
    for bi in rng.permutation(len(blocks)):
        k, rows = blocks[bi]
        lo, hi = rows[0], rows[-1] + 1
        codes_blk = np.asarray(data[k][0][lo:hi])[rows - lo]
        yb = data[k][1][rows]
        present = rng.permutation(np.unique(yb))
        for g0 in range(0, len(present), C):
            cls = np.sort(present[g0:g0 + C])
            m = np.flatnonzero(np.isin(yb, cls))
            yield cls, codes_blk[m], np.searchsorted(cls, yb[m])


t0 = time.time(); losses = []; seen = 0; total = passes * N; step = 0
for ps in range(int(np.ceil(passes))):
    for cls, cb, tg in pass_batches():
        if seen >= total:
            break
        lr = lr0 * 0.5 * (1 + np.cos(np.pi * min(1.0, seen / total)))
        seen += len(tg)
        ci = torch.from_numpy(cls)
        Wc = WT[ci].to(dev); Vc = VT[ci].to(dev); bc = b[ci].to(dev); vc = vb[ci].to(dev)
        G = torch.zeros_like(Wc); gb = torch.zeros_like(bc); lsum = 0.0
        for r0 in range(0, len(tg), ROWCHUNK):                 # rows in chunks: the GPU slice is small
            codes = torch.from_numpy(cb[r0:r0 + ROWCHUNK]).to(dev)
            tgt = torch.from_numpy(tg[r0:r0 + ROWCHUNK]).to(dev)
            x = pipeline.unpack(codes, P.bits, P.qscale, P.dims).sub_(MUd)
            s = x @ Wc.T + bc
            p = torch.softmax(s, 1)
            ar = torch.arange(len(tgt), device=dev)
            g = p.clone(); g[ar, tgt] -= 1
            if gamma > 0:
                wgt = (1 - p[ar, tgt]).clamp_min(1e-3) ** gamma
                g *= (wgt / wgt.mean())[:, None]
            g /= len(tg)
            G.addmm_(g.T, x); gb.add_(g.sum(0))
            if step % 500 == 0:
                lsum += float(-torch.log(p[ar, tgt].clamp_min(1e-12)).sum())
            del x, s, p, g
        Vc.mul_(0.9).add_(G).add_(Wc, alpha=wd); vc.mul_(0.9).add_(gb)
        Wc.add_(Vc, alpha=-lr); bc.add_(vc, alpha=-lr)
        WT[ci] = Wc.cpu(); VT[ci] = Vc.cpu(); b[ci] = bc.cpu(); vb[ci] = vc.cpu()
        del Wc, Vc, G, bc, vc, gb                      # free before the next step allocates its columns
        if step % 500 == 0:
            losses.append(lsum / len(tg))
            print(f"    step {step} seen {seen}/{int(total)} lr {lr:.2f} sampled-softmax loss {losses[-1]:.4f} {time.time() - t0:.0f}s", flush=True)
        step += 1
    if True:
        k = ps + 1
        t1, t5, W16, bb = evaluate()
        path = f"{model_dir}/{name}_pass{k}.npz"; np.savez(path, W=W16, b=bb)
        print(f"  pass {k}: DEV top1 {t1:.4f} top5 {t5:.4f} -> {path} ({time.time() - t0:.0f}s)", flush=True)
        with open(f"{OUT}/train_gpu_results.jsonl", "a") as f:
            f.write(json.dumps({"name": name, "pass": k, "passes": passes, "lr": lr0, "wd": wd, "C": C, "M": M, "init": init,
                                "gamma": gamma, "sets": SETS, "images": int(N), "dev_top1": float(t1), "dev_top5": float(t5),
                                "seconds": round(time.time() - t0)}) + "\n")
