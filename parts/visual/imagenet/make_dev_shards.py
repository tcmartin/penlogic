"""Write dev-split images from training shards 0-29 into 3 parquet files with the training-shard schema,
to test score.py the way it will be run on the sealed validation folder."""
import os, numpy as np, pyarrow as pa, pyarrow.parquet as pq
SRC = "/media/trevor/ac1a2184-6372-4fc3-914c-df1aa95655bd/trevor/datasets/imagenet-1k"
OUT = "/srv/ai/projects/nonneural-visual/imagenet/dev_shards"
os.makedirs(OUT, exist_ok=False)
ix = np.load("/srv/ai/projects/nonneural-visual/imagenet/index.npz")
tabs = []
for s in range(30):
    t = pq.read_table(f"{SRC}/train-{s:05d}-of-00294.parquet")
    rows = np.flatnonzero(ix["dev"][ix["shard"] == s])
    tabs.append(t.take(pa.array(rows)))
t = pa.concat_tables(tabs)
n = t.num_rows
for k in range(3):
    pq.write_table(t.slice(k * n // 3, (k + 1) * n // 3 - k * n // 3), f"{OUT}/dev-{k:05d}-of-00003.parquet")
print("wrote", n, "dev images")
