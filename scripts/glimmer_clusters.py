"""K-means word clusters (two granularities) from the Glimmer word tables
(penlogic/glimmer-v1 tables 0 and 4: 15,731 words x 512 signed bytes, read from model weights)."""
import json, numpy as np, sys
G = "/home/trevor/Projects/Research/penlogic/glimmer-v1/"
terms = json.load(open(G + "terms.json"))
n = len(terms)
X = np.concatenate([np.fromfile(G + f, dtype=np.int8).reshape(n, -1).astype(np.float32) for f in ("0", "4")], 1)
X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-6
rng = np.random.RandomState(0)


def kmeans(X, k, iters=25):
    C = X[rng.choice(len(X), k, replace=False)].copy()
    for it in range(iters):
        a = np.argmax(X @ C.T, 1)
        for j in range(k):
            m = a == j
            C[j] = X[m].mean(0) if m.any() else X[rng.randint(len(X))]
        C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-6
    return np.argmax(X @ C.T, 1)


coarse = kmeans(X, 128); fine = kmeans(X, 1024)
out = {}
for t, c, f in zip(terms, coarse, fine):
    w = t.strip().lower()
    if w and w.isalpha() and w not in out:
        out[w] = [int(c), int(f)]
json.dump(out, open(sys.argv[1], "w"))
print(len(out), "words")
