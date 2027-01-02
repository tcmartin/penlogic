"""One sequential pass over the training shards: encode Fisher vectors for the dev split and a training subset.

Each named set is a range of per-class hash ranks: ranks 0-24 are the dev split, ranks >= 25 are training.
Running with "dev:0:25 train:25:225" encodes dev plus 200 training images per class in one pass; a later
pass "train2:225:425" adds more. Classes with fewer images simply give fewer.
Output (in OUT/feat/): <set>_X.u8 (uint8 memmap of packed codes, see pipeline.py), <set>_y.npy, <set>_idx.npy
(rows of index.npz), and a per-pass progress file so a restart skips finished shards.
usage: extract.py MODEL_DIR WORKERS DEVICE(cpu|cuda) SET:LO:HI [SET:LO:HI ...]"""
import os, sys, time, json, threading, queue, numpy as np, pyarrow.parquet as pq
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline

SRC = "/media/trevor/ac1a2184-6372-4fc3-914c-df1aa95655bd/trevor/datasets/imagenet-1k"
OUT = "/srv/ai/projects/nonneural-visual/imagenet"


def claim(s):
    """Two extractors (e.g. CPU ascending, GPU descending) can share a pass: each shard is claimed once."""
    try:
        os.close(os.open(f"{CLAIMS}/{s}", os.O_CREAT | os.O_EXCL)); return True
    except FileExistsError:
        return False


def reader(shards, want, q):
    for s in shards:
        if not claim(s):
            continue
        rows = want[s]
        if len(rows) == 0:
            q.put((s, [], [])); continue
        f = pq.ParquetFile(f"{SRC}/train-{s:05d}-of-00294.parquet")
        col = f.read(columns=["image"]).column("image").combine_chunks().field("bytes")
        q.put((s, rows, [col[int(r)].as_py() for r in rows]))
    q.put(None)


if __name__ == "__main__":
    model_dir, workers, device = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    specs = [(a, int(b), int(c)) for a, b, c in (x.split(":") for x in sys.argv[4:])]
    P = pipeline.Pipeline(model_dir, device)
    dim = P.packed_dim
    ix = np.load(f"{OUT}/index.npz")
    sh, row, lab, rank, dev = ix["shard"], ix["row"], ix["label"], ix["rank"], ix["dev"]
    fd = f"{OUT}/feat"; os.makedirs(fd, exist_ok=True)
    sets = {}
    anym = np.zeros(len(sh), bool)
    for name, lo, hi in specs:
        m = (rank >= lo) & (rank < hi); anym |= m
        idx = np.flatnonzero(m)                      # index order = shard order
        pos = np.full(len(sh), -1, np.int64); pos[idx] = np.arange(len(idx))
        path = f"{fd}/{name}_X.u8"
        if not os.path.exists(path):                 # sparse file of the final size
            with open(path, "wb") as f:
                f.truncate(len(idx) * dim)
        X = os.open(path, os.O_RDWR)                 # rows are written with pwrite: no big mapping held in memory
        np.save(f"{fd}/{name}_y.npy", lab[idx].astype(np.int16)); np.save(f"{fd}/{name}_idx.npy", idx)
        sets[name] = (m, pos, X)
    prog = f"{fd}/done_" + "_".join(n for n, _, _ in specs) + ".txt"
    done = set(int(l) for l in open(prog)) if os.path.exists(prog) else set()
    sj = f"{fd}/sets.json"
    reg = json.load(open(sj)) if os.path.exists(sj) else {}
    reg.update({n: os.path.basename(prog) for n, _, _ in specs}); json.dump(reg, open(sj, "w"))
    todo = [s for s in range(294) if s not in done]
    if os.environ.get("EXTRACT_ORDER") == "desc":
        todo = todo[::-1]
    CLAIMS = prog[:-4] + "_claims"; os.makedirs(CLAIMS, exist_ok=True)
    # a claim left by a crashed run marks an unfinished shard: clear the claims dir by hand (when no
    # extractor is running) before restarting
    base = np.searchsorted(sh, np.arange(294))
    ends = np.append(base[1:], len(sh))
    want = {s: np.flatnonzero(anym[base[s]:ends[s]]) for s in todo}
    print(f"{dim} bytes/img; sets", {n: int(v[0].sum()) for n, v in sets.items()}, f"shards to do {len(todo)}", flush=True)
    q = queue.Queue(maxsize=1)
    threading.Thread(target=reader, args=(todo, want, q), daemon=True).start()
    t0 = time.time(); n = 0
    with Pool(workers, initializer=pipeline.worker_init, initargs=(model_dir if device == "cpu" else None,)) as pool:
        while True:
            item = q.get()
            if item is None:
                break
            s, rows, blobs = item
            if device == "cpu":
                codes = pool.map(pipeline.worker_encode_cpu, blobs, chunksize=4)
            else:
                codes = P.encode_list(pool.map(pipeline.worker_decode, blobs, chunksize=8))
            for r, c in zip(rows, codes):
                i = base[s] + r
                for name, (m, pos, X) in sets.items():
                    if m[i]:
                        os.pwrite(X, np.ascontiguousarray(c, np.uint8).tobytes(), int(pos[i]) * dim)
            for _, _, X in sets.values():
                os.fsync(X)
            with open(prog, "a") as f:
                f.write(f"{s}\n")
            n += len(rows)
            el = time.time() - t0
            print(f"shard {s} imgs {n} {n / el:.1f} img/s elapsed {el / 60:.1f} min", flush=True)
    print("finished", flush=True)
