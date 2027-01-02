"""Index all training shards (path + label only, no image bytes) and make the development split.
Dev split: for each class, the 25 images with the smallest sha256(image path). Everything else is training.
Writes index.npz with shard, row, label, hash rank and a split flag."""
import glob, hashlib, sys, numpy as np, pyarrow.parquet as pq

SRC = "/media/trevor/ac1a2184-6372-4fc3-914c-df1aa95655bd/trevor/datasets/imagenet-1k"
OUT = "/srv/ai/projects/nonneural-visual/imagenet/index.npz"
DEV_PER_CLASS = 25

shards = sorted(glob.glob(f"{SRC}/train-*.parquet"))
assert len(shards) == 294, len(shards)
S, R, Y, H, P = [], [], [], [], []
for si, f in enumerate(shards):
    t = pq.ParquetFile(f, pre_buffer=False).read(columns=["image.path", "label"])
    paths = t.column("image").combine_chunks().field("path").to_pylist()
    labels = t.column("label").to_numpy()
    for r, (p, y) in enumerate(zip(paths, labels)):
        S.append(si); R.append(r); Y.append(y); P.append(p)
        H.append(int(hashlib.sha256(p.encode()).hexdigest()[:15], 16))
S, R, Y, H = map(np.array, (S, R, Y, H))
order = np.lexsort((H, Y))                     # by class, then hash
rank = np.empty(len(Y), np.int64)
starts = np.searchsorted(Y[order], np.arange(1000))
for c in range(1000):
    e = starts[c + 1] if c < 999 else len(Y)
    rank[order[starts[c]:e]] = np.arange(e - starts[c])
dev = rank < DEV_PER_CLASS
np.savez(OUT, shard=S.astype(np.int16), row=R.astype(np.int32), label=Y.astype(np.int16), rank=rank.astype(np.int32),
         dev=dev, path=np.array(P))
cnt = np.bincount(Y, minlength=1000)
print("images", len(Y), "dev", dev.sum(), "per-class train min/max", cnt.min() - 25, cnt.max() - 25)
