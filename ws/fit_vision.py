"""Build ws/photo_km.npz: the code-only Imagenette classifier from nonneural-visual (single-layer
k-means features, Coates & Ng 2011, 1600 words; 79.9% on Imagenette val) as primal ridge weights,
so the workspace can classify one photo without the training set.

    python3 ws/fit_vision.py        (about 2 GB of RAM; run under systemd-run)
"""
import numpy as np
from pathlib import Path

U = Path(__file__).resolve().parent.parent / "parts" / "visual" / "understand"
d = np.load(U / "features_kmeans1600.npz")
Xtr, ytr, Xva, yva = d["Xtr"].astype(np.float64), d["ytr"], d["Xva"], d["yva"]
mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
A = (Xtr - mu) / sd
del Xtr
lam = 300.0                                      # chosen on a fifth of train by kmeans_features.py
W = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (np.eye(10)[ytr] * 2 - 1))
S = ((Xva - mu) / sd) @ W
acc = float((S.argmax(1) == yva).mean())
top = np.sort(S, 1)
margin = top[:, -1] - top[:, -2]
right = S.argmax(1) == yva
cut = float(np.quantile(margin[right], 0.25))     # flag answers below the 25th percentile margin as uncertain
k = np.load(U / "kmeans_dict.npz")
np.savez_compressed(Path(__file__).parent / "photo_km.npz", mu=mu.astype("f4"), sd=sd.astype("f4"), w=W.astype("f4"),
                    mean=k["mean"], W=k["W"], C=k["C"], cutoff=np.float32(cut))
print(f"val top-1 {acc:.4f} ({right.sum()}/{len(yva)}); uncertain-margin cutoff {cut:.3f}")
