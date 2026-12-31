"""What does a patch-embedding layer keep of a patch, independent of how the filters are rotated?
The answer is its Gram matrix M = W^T W on patch space. If M is close to diagonal in a fixed
basis (2-D DCT x opponent colour), the whole bank reduces to one gain per basis function,
and further to a short curve of gain against spatial frequency per colour channel."""
import json, sys, numpy as np
from PIL import Image
from scipy.fft import dct

B = "/srv/ai/projects/nonneural-visual/banks"
HERE = "/home/trevor/Projects/Research/nonneural-visual/understand"

def dct_basis(k):
    D = dct(np.eye(k), norm="ortho", axis=0)             # rows = 1-D DCT basis vectors
    return np.einsum("ui,vj->uvij", D, D).reshape(k * k, k * k)   # (uv, ij)

OPP = np.array([[1, 1, 1], [1, -1, 0], [1, 1, -2]], float)
OPP /= np.linalg.norm(OPP, axis=1, keepdims=True)          # brightness, red-green, blue-yellow

def basis(k):
    """Orthonormal basis of 3*k*k patch space: colour (opponent) x 2-D DCT. Index c*k*k + u*k + v."""
    D = dct_basis(k)
    return np.einsum("cr,fp->cfrp", OPP, D).reshape(3 * k * k, 3 * k * k)   # patch layout (r, i, j)

def analyse(name, std):
    w = np.load(f"{B}/{name}.npy")
    F, C, k, _ = w.shape
    # fold the input normalisation into the filters so they act on raw [0,1] pixels
    w = w / np.array(std)[None, :, None, None]
    W = w.reshape(F, -1)
    M = W.T @ W
    Q = basis(k)
    G = Q @ M @ Q.T                                      # Gram in DCT x colour basis
    diag = np.diag(G)
    off = (G ** 2).sum() - (diag ** 2).sum()
    diag_share = float((diag ** 2).sum() / (G ** 2).sum())
    # How well does the diagonal alone reproduce what the layer keeps?  Compare the
    # subspace the bank sees (top eigenvectors of M) with the top-gain DCT functions.
    e, V = np.linalg.eigh(M)
    e, V = e[::-1], V[:, ::-1]
    r = int(np.searchsorted(np.cumsum(e) / e.sum(), 0.95) + 1)
    top = np.argsort(-diag)[:r]
    overlap = float(np.linalg.norm(V[:, :r].T @ Q[top].T) ** 2 / r)   # 1 = same subspace
    # gain curve: average sqrt(diagonal) by colour channel and radial frequency
    u = np.arange(k)
    rad = np.round(np.hypot(u[:, None], u[None, :])).astype(int).ravel()
    curve = {}
    for c, cn in enumerate(("bright", "red_green", "blue_yellow")):
        d = np.sqrt(np.maximum(diag[c * k * k:(c + 1) * k * k], 0))
        curve[cn] = [round(float(d[rad == f].mean()), 3) for f in range(rad.max() + 1)]
    # Is the gain also direction-dependent?  share of variance of the diagonal explained by the radial curve
    full = np.sqrt(np.maximum(diag, 0))
    pred = np.concatenate([np.array(curve[cn])[rad] for cn in curve])
    radial_r2 = float(1 - ((full - pred) ** 2).sum() / ((full - full.mean()) ** 2).sum())
    np.save(f"{B}/{name}_gain_diag.npy", full.astype(np.float32))
    json.dump(curve, open(f"{B}/{name}_gain_curve.json", "w"))
    # picture: top 64 eigen-filters of M (what the bank "looks for", up to rotation)
    g = 8
    im = np.ones((g * (k + 1), g * (k + 1), 3))
    for t in range(64):
        a = V[:, t].reshape(3, k, k).transpose(1, 2, 0)
        a = 0.5 + a / (2 * np.abs(a).max())
        i, j = divmod(t, g)
        im[i * (k + 1):i * (k + 1) + k, j * (k + 1):j * (k + 1) + k] = a
    Image.fromarray((im * 255).astype(np.uint8)).resize((g * (k + 1) * 6,) * 2, Image.NEAREST).save(f"{HERE}/eigenfilters_{name}.png")
    out = {"rank_for_95pct_energy": r, "gram_energy_on_dct_colour_diagonal": round(diag_share, 3),
           "subspace_overlap_top_eigen_vs_top_dct": round(overlap, 3), "radial_curve_r2": round(radial_r2, 3),
           "energy_by_colour": [round(float(diag[c * k * k:(c + 1) * k * k].sum() / diag.sum()), 3) for c in range(3)],
           "curve": curve}
    print(name, json.dumps(out), flush=True)
    return out

if __name__ == "__main__":
    names = sys.argv[1:] or ["qwen35_08b", "qwen4_35b_mmproj", "dinov2_g14", "glimmer_mmproj"]
    rep = json.load(open(f"{HERE}/gram_report.json")) if sys.argv[1:] else {}
    for name in names:
        std = json.load(open(f"{B}/{name}.json"))["std"]
        rep[name] = analyse(name, std)
    json.dump(rep, open(f"{HERE}/gram_report.json", "w"), indent=1)
