"""Write the articles of the full dump that the current index lacks into ' = Title = ' text shards.

Input parquet is untrusted data: read with python3 -I; only the title and text columns are used.
  python3 -I extract_missing.py OLD_TITLES.txt PARQUET_DIR OUT_DIR
"""
import glob, os, sys
import pyarrow.parquet as pq

old = set(l.rstrip("\n") for l in open(sys.argv[1], encoding="utf8"))
print("old titles", len(old), flush=True)
out_dir = sys.argv[3]
os.makedirs(out_dir, exist_ok=True)
LIMIT = 2_000_000_000
shard, size, out, kept, skipped = 0, 0, None, 0, 0
for f in sorted(glob.glob(os.path.join(sys.argv[2], "train-*.parquet"))):
    pf = pq.ParquetFile(f)
    for batch in pf.iter_batches(batch_size=2000, columns=["title", "text"]):
        for title, text in zip(batch.column("title").to_pylist(), batch.column("text").to_pylist()):
            if title in old:
                skipped += 1
                continue
            title = (title or "").replace("\n", " ").strip()
            if not title or not text:
                continue
            doc = f" = {title} = \n\n{text.strip()}\n\n".encode("utf8")
            if out is None or size + len(doc) > LIMIT:
                if out:
                    out.close()
                out = open(os.path.join(out_dir, f"missing{shard}.txt"), "wb")
                print("shard", shard, flush=True)
                shard, size = shard + 1, 0
            out.write(doc)
            size += len(doc)
            kept += 1
    print(os.path.basename(f), "kept", kept, "skipped", skipped, flush=True)
if out:
    out.close()
print("done kept", kept, "skipped", skipped)
