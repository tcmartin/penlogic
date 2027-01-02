"""Score the frozen classifier on a folder of parquet shards (same format as the ImageNet-1k training shards).

1. Reads only the image column, predicts every image, and writes all predictions to OUT_FILE
   (refuses to overwrite). Labels are not read until that file is closed.
2. Prints the sha256 of the predictions file.
3. Reads the label column and prints top-1 and top-5 accuracy.

usage: python3 score.py PARQUET_DIR OUT_FILE [WORKERS] [DEVICE cpu|cuda]
No neural network runs anywhere: decode JPEG -> dense SIFT + colour statistics -> PCA -> Fisher vector
against fixed GMM tables -> 4-bit codes -> one linear classifier."""
import glob, hashlib, json, os, sys, time, numpy as np, pyarrow.parquet as pq, torch
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pipeline

MODEL = os.path.join(HERE, "model")

if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    device = sys.argv[4] if len(sys.argv) > 4 else "cpu"
    shards = sorted(glob.glob(os.path.join(src, "*.parquet")))
    assert shards, f"no parquet files in {src}"
    fh = open(out, "x")                        # refuses to overwrite an existing file
    torch.set_num_threads(workers)
    P = pipeline.Pipeline(MODEL, device)
    clf = np.load(f"{MODEL}/classifier.npz")
    W = torch.from_numpy(clf["W"].astype(np.float32)); b = torch.from_numpy(clf["b"])
    # optional pair specialists (confusions.py): when the top two classes are a known confused pair and the
    # main margin is below the threshold, a two-class ridge classifier decides their order
    SP = None
    if os.path.exists(f"{MODEL}/specialists.npz"):
        sp = np.load(f"{MODEL}/specialists.npz")
        SP = ({(int(a), int(c)): k for k, (a, c) in enumerate(sp["pairs"])}, torch.from_numpy(sp["W"].astype(np.float32)),
              torch.from_numpy(sp["b"]), float(sp["threshold"]))
    t0 = time.time(); n = 0
    with Pool(workers, initializer=pipeline.worker_init, initargs=(MODEL if device == "cpu" else None,)) as pool:
        for path in shards:
            col = pq.ParquetFile(path).read(columns=["image"]).column("image").combine_chunks()
            blobs = [x.as_py() for x in col.field("bytes")]
            names = col.field("path").to_pylist()
            if device == "cpu":
                codes = np.stack(pool.map(pipeline.worker_encode_cpu, blobs, chunksize=4))
            else:
                codes = P.encode_list(pool.map(pipeline.worker_decode, blobs, chunksize=8))
            del blobs, col
            for s in range(0, len(codes), 512):
                x = pipeline.unpack(torch.from_numpy(codes[s:s + 512]), P.bits, P.qscale, P.dims)
                sc = x @ W + b
                tv, ti = sc.topk(5, 1)
                top = ti.numpy()
                if SP is not None:
                    for j in range(len(top)):
                        a, c = int(top[j, 0]), int(top[j, 1]); key = (min(a, c), max(a, c))
                        if key in SP[0] and float(tv[j, 0] - tv[j, 1]) < SP[3]:
                            k = SP[0][key]
                            first = key[0] if float(x[j] @ SP[1][:, k] + SP[2][k]) > 0 else key[1]
                            if first != a:
                                top[j, 0], top[j, 1] = c, a
                for j, t in enumerate(top):
                    r = s + j
                    fh.write(json.dumps({"shard": os.path.basename(path), "row": r, "path": names[r],
                                         "top5": [int(c) for c in t]}) + "\n")
            n += len(codes)
            print(f"{os.path.basename(path)}: {n} images, {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    fh.close()
    print("predictions", out, "images", n)
    print("sha256", hashlib.sha256(open(out, "rb").read()).hexdigest(), flush=True)
    # only now read labels
    preds = [json.loads(l) for l in open(out)]
    labels = {}
    for path in shards:
        labels[os.path.basename(path)] = pq.ParquetFile(path).read(columns=["label"]).column("label").to_numpy()
    y = np.array([labels[p["shard"]][p["row"]] for p in preds])
    top = np.array([p["top5"] for p in preds])
    print(f"top-1 {np.mean(top[:, 0] == y):.4f}  top-5 {np.mean((top == y[:, None]).any(1)):.4f}  (n={len(y)}, {time.time() - t0:.0f}s)")
