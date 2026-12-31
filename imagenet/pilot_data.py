"""Pilot data from the first 20 training shards (no dev images):
- pilot set: classes 0, 10, ..., 990 (100 classes), all their non-dev images in these shards
- codebook sample: 8,000 random non-dev images from all classes (for PCA and GMM fitting)"""
import pickle, numpy as np, pyarrow.parquet as pq
SRC = "/media/trevor/ac1a2184-6372-4fc3-914c-df1aa95655bd/trevor/datasets/imagenet-1k"
OUT = "/srv/ai/projects/nonneural-visual/imagenet"
ix = np.load(f"{OUT}/index.npz")
sh, row, lab, dev = ix["shard"], ix["row"], ix["label"], ix["dev"]
rng = np.random.default_rng(0)
m20 = (sh < 20) & ~dev
cand = np.flatnonzero(m20)
book = set(rng.choice(cand, 8000, replace=False).tolist())
pilot = set(np.flatnonzero(m20 & (lab % 10 == 0)).tolist())
want = book | pilot
P = {"pilot": [], "book": []}
base = np.searchsorted(sh, np.arange(20))   # index is in shard order
for s in range(20):
    f = pq.ParquetFile(f"{SRC}/train-{s:05d}-of-00294.parquet")
    imgs = f.read(columns=["image"]).column("image").combine_chunks().field("bytes")
    for r in range(len(imgs)):
        i = base[s] + r
        assert row[i] == r and sh[i] == s
        if i in pilot: P["pilot"].append((int(i), int(lab[i]), imgs[r].as_py()))
        if i in book: P["book"].append((int(i), int(lab[i]), imgs[r].as_py()))
    print(s, len(P["pilot"]), len(P["book"]), flush=True)
pickle.dump(P, open(f"{OUT}/pilot.pkl", "wb"))
