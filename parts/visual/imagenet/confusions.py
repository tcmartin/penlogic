"""Read the dev confusions of a classifier and try one revision: pairwise specialists.

1. Score the dev split, list the most confused class pairs (true a predicted as b, counted both ways).
2. For the top PAIRS pairs, fit a ridge classifier on the training codes of just those two classes
   (kernel form: about 400 images per pair).
3. At test time, when the top-2 classes of the main classifier are a specialist pair and the main
   margin is below a threshold, the specialist decides their order.
The threshold is chosen on one half of dev (by hash rank parity) and reported on the other half, so the
reported change is not tuned on the images it is measured on.

usage: confusions.py MODEL_DIR CLASSIFIER_NPZ [PAIRS]"""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline

OUT = "/srv/ai/projects/nonneural-visual/imagenet"; fd = f"{OUT}/feat"
model_dir, clf = sys.argv[1], sys.argv[2]
NPAIRS = int(sys.argv[3]) if len(sys.argv) > 3 else 300
torch.set_num_threads(4)
P = pipeline.Pipeline(model_dir, "cpu")
ix = np.load(f"{OUT}/index.npz")
c = np.load(clf); W = torch.from_numpy(c["W"].astype(np.float32)); b = torch.from_numpy(c["b"])
yd = np.load(f"{fd}/dev_y.npy").astype(int); Xd = np.memmap(f"{fd}/dev_X.u8", np.uint8, "r", shape=(len(yd), P.packed_dim))
half = ix["rank"][np.load(f"{fd}/dev_idx.npy")] % 2          # 0 = choose, 1 = report

S = []
for s in range(0, len(yd), 1000):
    x = pipeline.unpack(torch.from_numpy(np.asarray(Xd[s:s + 1000])), P.bits, P.qscale, P.dims)
    S.append((x @ W + b).numpy())
S = np.concatenate(S)
top = np.argsort(-S, 1)[:, :5]
print(f"dev top1 {np.mean(top[:, 0] == yd):.4f} top5 {np.mean((top == yd[:, None]).any(1)):.4f}")

# confusion pairs
C = np.zeros((1000, 1000), np.int32)
np.add.at(C, (yd, top[:, 0]), 1)
np.fill_diagonal(C, 0)
sym = C + C.T
iu = np.triu_indices(1000, 1)
order = np.argsort(-sym[iu])[:NPAIRS]
pairs = [(int(iu[0][k]), int(iu[1][k]), int(sym[iu][k])) for k in order]
names = None
try:
    import pyarrow.parquet as pq
    meta = json.loads(pq.ParquetFile("/media/trevor/ac1a2184-6372-4fc3-914c-df1aa95655bd/trevor/datasets/imagenet-1k/train-00000-of-00294.parquet").schema_arrow.metadata[b"huggingface"])
    names = meta["info"]["features"]["label"]["names"]
except Exception as e:
    print("class names unavailable", e)
print("most confused pairs (count on dev, both directions):")
for a, bb, n in pairs[:25]:
    print(f"  {n:3d}  {a} {names[a][:30] if names else ''}  <->  {bb} {names[bb][:30] if names else ''}")
per_class = 1 - np.bincount(yd, weights=(top[:, 0] == yd), minlength=1000) / np.bincount(yd, minlength=1000)
worst = np.argsort(-per_class)[:15]
print("worst classes (dev error):", [(int(k), names[k][:20] if names else '', round(float(per_class[k]), 2)) for k in worst])

# training codes per class (from every finished training set)
reg = json.load(open(f"{fd}/sets.json"))
rows = {}
for n in sorted(reg):
    if not n.startswith("train"):
        continue
    y = np.load(f"{fd}/{n}_y.npy").astype(int); idx = np.load(f"{fd}/{n}_idx.npy")
    done = np.zeros(294, bool); done[[int(l) for l in open(f"{fd}/{reg[n]}")]] = True
    ok = done[ix["shard"][idx]]
    X = np.memmap(f"{fd}/{n}_X.u8", np.uint8, "r", shape=(len(y), P.packed_dim))
    rows[n] = (X, y, ok)


def class_codes(k, cap=600):
    out = []
    for X, y, ok in rows.values():
        r = np.flatnonzero((y == k) & ok)[:cap]
        if len(r):
            out.append(np.asarray(X[np.sort(r)]))
    return pipeline.unpack(torch.from_numpy(np.concatenate(out)), P.bits, P.qscale, P.dims)


spec = {}
for a, bb, n in pairs:
    xa, xb = class_codes(a), class_codes(bb)
    Xp = torch.cat([xa, xb]).double(); yp = torch.cat([torch.ones(len(xa)), -torch.ones(len(xb))]).double()
    mu = Xp.mean(0); Xc = Xp - mu
    K = Xc @ Xc.T
    alpha = torch.linalg.solve(K + 0.3 * torch.eye(len(K), dtype=torch.float64), yp - yp.mean())
    w = (Xc.T @ alpha).float(); bias = float(yp.mean() - mu.float() @ w)
    spec[(a, bb)] = (w, bias)
print(f"fitted {len(spec)} pair specialists")

# apply to dev: candidates are images whose top-2 is a specialist pair
x_all = None
cand = []
for i in range(len(yd)):
    t0, t1 = int(top[i, 0]), int(top[i, 1])
    key = (min(t0, t1), max(t0, t1))
    if key in spec:
        cand.append((i, key, S[i, t0] - S[i, t1]))
print(f"{len(cand)} dev images have a specialist pair as their top 2")
res = []
for i, key, margin in cand:
    x = pipeline.unpack(torch.from_numpy(np.asarray(Xd[i:i + 1])), P.bits, P.qscale, P.dims)[0]
    w, bias = spec[key]
    v = float(x @ w + bias)                   # > 0 means the first class of the pair
    res.append((i, key[0] if v > 0 else key[1], margin))


def acc_with(th, which):
    pred = top[:, 0].copy()
    for i, p, m in res:
        if m < th:
            pred[i] = p
    m = half == which
    return np.mean(pred[m] == yd[m])


base = [np.mean(top[half == h, 0] == yd[half == h]) for h in (0, 1)]
ths = [0, 0.25, 0.5, 1, 2, 4, 1e9]
choose = {th: acc_with(th, 0) for th in ths}
best = max(ths, key=lambda t: choose[t])
print("choice half: base %.4f" % base[0], {t: round(v, 4) for t, v in choose.items()})
print(f"REPORT half: base top1 {base[1]:.4f}, with specialists (threshold {best}) {acc_with(best, 1):.4f}")

# save the specialists for score.py: pair (a, b), weights (float16), bias, and the threshold chosen on half 0
out = os.environ.get("SPEC_OUT")
if out:
    keys = sorted(spec)
    np.savez(out, pairs=np.array(keys, np.int32), W=torch.stack([spec[k][0] for k in keys], 1).numpy().astype(np.float16),
             b=np.array([spec[k][1] for k in keys], np.float32), threshold=np.float32(min(best, 1e6)), classifier=os.path.basename(clf))
    print("saved", out)
