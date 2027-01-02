"""Cache Imagenette as 160x160 centre crops (uint8, memory-mapped .npy) so that every
filter-bank variant can be scored without decoding 13k JPEGs again."""
import glob, os, sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, "/home/trevor/Projects/Research/nonneural-vision")
from features import load

ROOT = "/home/trevor/Projects/Research/nonneural-vision/data/imagenette2-320"
OUT = "/srv/ai/projects/nonneural-visual/cache"

def one(p):
    return (load(p, 160) * 255).round().astype(np.uint8)

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    classes = sorted(os.listdir(f"{ROOT}/train"))
    for split in ("train", "val"):
        items = [(f, i) for i, c in enumerate(classes) for f in sorted(glob.glob(f"{ROOT}/{split}/{c}/*"))]
        X = np.lib.format.open_memmap(f"{OUT}/{split}_160.npy", "w+", np.uint8, (len(items), 160, 160, 3))
        with ProcessPoolExecutor(2) as ex:
            for k, a in enumerate(ex.map(one, [f for f, _ in items], chunksize=64)):
                X[k] = a
        X.flush()
        np.save(f"{OUT}/{split}_y.npy", np.array([y for _, y in items], np.int16))
        print(split, X.shape, flush=True)
    with open(f"{OUT}/classes.txt", "w") as f:
        f.write("\n".join(classes))
