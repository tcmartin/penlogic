"""Score the dev split with a classifier and optional pair specialists, exactly as score.py decides.
Reports top-1/top-5 on all of dev and on the half (hash rank odd) not used to choose the specialist threshold.
usage: eval_dev.py MODEL_DIR CLASSIFIER_NPZ [SPECIALISTS_NPZ]"""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline
OUT = "/srv/ai/projects/nonneural-visual/imagenet"; fd = f"{OUT}/feat"
P = pipeline.Pipeline(sys.argv[1], "cpu"); c = np.load(sys.argv[2])
W = torch.from_numpy(c["W"].astype(np.float32)); b = torch.from_numpy(c["b"])
SP = None
if len(sys.argv) > 3:
    sp = np.load(sys.argv[3])
    SP = ({(int(a), int(d)): k for k, (a, d) in enumerate(sp["pairs"])}, torch.from_numpy(sp["W"].astype(np.float32)),
          torch.from_numpy(sp["b"]), float(sp["threshold"]))
torch.set_num_threads(4)
y = np.load(f"{fd}/dev_y.npy").astype(int)
half = np.load(f"{OUT}/index.npz")["rank"][np.load(f"{fd}/dev_idx.npy")] % 2
X = np.memmap(f"{fd}/dev_X.u8", np.uint8, "r", shape=(len(y), P.packed_dim))
T0, T1 = [], []
for s in range(0, len(y), 1000):
    x = pipeline.unpack(torch.from_numpy(np.array(X[s:s + 1000])), P.bits, P.qscale, P.dims)
    tv, ti = (x @ W + b).topk(5, 1)
    top = ti.numpy(); T0.append(top.copy())
    if SP is not None:
        for j in range(len(top)):
            a, d = int(top[j, 0]), int(top[j, 1]); key = (min(a, d), max(a, d))
            if key in SP[0] and float(tv[j, 0] - tv[j, 1]) < SP[3]:
                k = SP[0][key]
                first = key[0] if float(x[j] @ SP[1][:, k] + SP[2][k]) > 0 else key[1]
                if first != a:
                    top[j, 0], top[j, 1] = d, a
    T1.append(top)
for name, T in (("main", np.concatenate(T0)), ("with specialists", np.concatenate(T1))):
    t1 = T[:, 0] == y; t5 = (T == y[:, None]).any(1)
    print(f"{name:17s} dev top1 {t1.mean():.4f} top5 {t5.mean():.4f} | report half top1 {t1[half == 1].mean():.4f}")
