"""Export Qwen3.5-0.8B word vectors (PCA to 128 dims, unit length, lowercase keys) for bytelm/fuzzside."""
import numpy as np, struct
z = np.load('data/wordvec.npz', allow_pickle=True)
W = [str(w) for w in z['words']]; M = z['q08'].astype(np.float32)
M -= M.mean(0)
_, _, Vt = np.linalg.svd(M[np.random.default_rng(0).choice(len(M), 4000, replace=False)], full_matrices=False)
P = M @ Vt[:128].T
P /= np.linalg.norm(P, axis=1, keepdims=True) + 1e-8
seen = {}
for w, v in zip(W, P):
    if not w.startswith('#'):
        seen.setdefault(w.lower(), v)
with open('data/big/q08_words128.bin', 'wb') as f:
    f.write(struct.pack('<II', len(seen), 128))
    for k, v in seen.items():
        b = k.encode(); f.write(struct.pack('<B', len(b))); f.write(b); f.write(v.astype('<f4').tobytes())
print(len(seen))
