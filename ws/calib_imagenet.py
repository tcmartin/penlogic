"""Calibrate when an ImageNet label is stated, on the classifier's own dev split (25,000 training-set images it
never trained on; features stored by the ImageNet agent in /srv/ai/projects/nonneural-visual/imagenet/feat).
Prints top-1 precision and coverage by softmax-probability threshold and by top-1 margin."""
import json, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(os.path.dirname(HERE), "parts", "visual", "imagenet")
sys.path.insert(0, ROOT)
import pipeline  # noqa: E402
FD = "/srv/ai/projects/nonneural-visual/imagenet/feat"
P = pipeline.Pipeline(os.path.join(ROOT, "model"), "cpu")
c = np.load(os.path.join(ROOT, "model", "classifier.npz"))
W = torch.from_numpy(c["W"].astype(np.float32)); b = torch.from_numpy(c["b"])
torch.set_num_threads(2)
y = np.load(f"{FD}/dev_y.npy").astype(int)
X = np.memmap(f"{FD}/dev_X.u8", np.uint8, "r", shape=(len(y), P.packed_dim))
prob, marg, right = [], [], []
for s in range(0, len(y), 500):
    x = pipeline.unpack(torch.from_numpy(np.array(X[s:s + 500])), P.bits, P.qscale, P.dims)
    sc = x @ W + b
    pr = torch.softmax(sc, 1)
    tv, ti = sc.topk(2, 1)
    prob += pr.gather(1, ti[:, :1])[:, 0].tolist()
    marg += (tv[:, 0] - tv[:, 1]).tolist()
    right += (ti[:, 0].numpy() == y[s:s + 500]).tolist()
prob, marg, right = np.array(prob), np.array(marg), np.array(right)
out = {"n": len(y), "top1": float(right.mean()), "by_prob": [], "by_margin": []}
for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
    m = prob >= t
    out["by_prob"].append([t, float(m.mean()), float(right[m].mean()) if m.any() else None])
for t in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0):
    m = marg >= t
    out["by_margin"].append([t, float(m.mean()), float(right[m].mean()) if m.any() else None])
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(HERE, "results", "calib_imagenet.json"), "w"), indent=1)
