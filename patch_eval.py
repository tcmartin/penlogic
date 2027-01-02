"""Fixed five-way evaluation. Disjoint source and query indices. No fitting on the digit corpus."""

from jepa_patch import basis, normalize, patches, dct, features, predict
import numpy as np
from PIL import Image
from sklearn.datasets import load_digits


def main():
    data = load_digits()
    x = patches(Image.fromarray(np.uint8(img * 15)) for img in data.images)
    rng = np.random.default_rng(151)
    u, s = basis()
    rand = np.linalg.qr(rng.normal(size=(196, 32)))[0].T
    shuffled = u[:, rng.permutation(196)]
    views = {
        "pixels": x,
        "DCT": normalize(x @ dct().T),
        "random": normalize(x @ rand.T),
        "permuted": normalize(x @ shuffled.T),
        "JEPA": normalize(x @ u.T),
        "JEPA weighted": normalize((x @ u.T) * s),
        "pixels + DCT": np.hstack([x, normalize(x @ dct().T)]),
        "combined": features(x),
    }
    tasks = []
    for _ in range(300):
        labels = rng.choice(10, 5, replace=False)
        support = []
        queries = []
        for j in labels:
            pool = np.flatnonzero(data.target == j)
            support.extend(rng.choice(pool[: len(pool) // 2], 2, replace=False))
            queries.extend(rng.choice(pool[len(pool) // 2 :], 4, replace=False))
        tasks.append(support + queries)
    tasks = np.array(tasks)
    y = np.eye(5).repeat(2, axis=0)
    for name, view in views.items():
        hits = []
        for part in np.array_split(tasks, 12):
            z = normalize(view[part])
            p = predict(z @ z.transpose(0, 2, 1), 10, y)
            hits.extend((p.argmax(-1) == np.arange(5).repeat(4)).sum(1))
        print(name, sum(hits), "of", len(tasks) * 20, flush=True)


if __name__ == "__main__":
    main()
