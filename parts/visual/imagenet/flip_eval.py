"""Test-time flip: average the classifier scores of each dev image and its mirror image.
usage: flip_eval.py MODEL_DIR CLASSIFIER_NPZ"""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline
OUT = "/srv/ai/projects/nonneural-visual/imagenet"; fd = f"{OUT}/feat"
P = pipeline.Pipeline(sys.argv[1], "cpu"); c = np.load(sys.argv[2])
W = torch.from_numpy(c["W"].astype(np.float32)); b = torch.from_numpy(c["b"])
torch.set_num_threads(4)
y = np.load(f"{fd}/dev_y.npy").astype(int)
assert (np.load(f"{fd}/devflip_idx.npy") == np.load(f"{fd}/dev_idx.npy")).all()
def scores(n):
    X = np.memmap(f"{fd}/{n}_X.u8", np.uint8, "r", shape=(len(y), P.packed_dim))
    return np.concatenate([(pipeline.unpack(torch.from_numpy(np.array(X[s:s + 1000])), P.bits, P.qscale, P.dims) @ W + b).numpy()
                           for s in range(0, len(y), 1000)])
S0, S1 = scores("dev"), scores("devflip")
for name, S in (("plain", S0), ("mirror only", S1), ("average", (S0 + S1) / 2)):
    top = np.argsort(-S, 1)[:, :5]
    print(f"{name:12s} top1 {np.mean(top[:, 0] == y):.4f} top5 {np.mean((top == y[:, None]).any(1)):.4f}")
