"""Turn Wikipedia parquet files into text shards under 2 GB, leaving out every article that appears
in the WikiText-103 validation or test sets or in the fresh December 2026 list."""
import glob, json, re, sys
import pyarrow.parquet as pq
banned = set()
for split in ("validation", "test"):
    for m in re.finditer(r"^ = ([^=].*?) = $", open(f"data/wikitext103/{split}.txt", encoding="utf8").read(), re.M):
        banned.add(m.group(1).strip().lower())
try:
    banned |= {t.lower() for t in json.load(open("data/fresh/titles.json"))}
except FileNotFoundError:
    pass
# WikiText's raw text spaces out some punctuation (" @-@ ", " , "); normalise titles the same way both ways.
norm = lambda t: re.sub(r"\s+", " ", re.sub(r" @(.)@ ", r"\1", t)).strip().lower()
banned = {norm(t) for t in banned}
print("banned titles", len(banned))
LIMIT = 2_000_000_000
shard, size, out, kept, skipped = 0, 0, None, 0, 0
for f in sorted(glob.glob(sys.argv[1] + "/train-*.parquet")):
    t = pq.read_table(f, columns=["title", "text"])
    for title, text in zip(t.column("title").to_pylist(), t.column("text").to_pylist()):
        if norm(title) in banned:
            skipped += 1
            continue
        doc = f" = {title} = \n\n{text.strip()}\n\n".encode("utf8")
        if out is None or size + len(doc) > LIMIT:
            if out:
                out.close()
            out = open(f"{sys.argv[1]}/more{shard}.txt", "wb")
            print("shard", shard, flush=True)
            shard, size = shard + 1, 0
        out.write(doc)
        size += len(doc)
        kept += 1
out.close()
print("kept", kept, "skipped", skipped)
