"""Hand-written image features (no learned weights): colour histograms, gradient orientation
histograms on a spatial pyramid, and local binary pattern texture codes."""
import numpy as np
from PIL import Image

def load(path, size=160):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = size / min(w, h)
    im = im.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BILINEAR)
    w, h = im.size
    l, t = (w - size) // 2, (h - size) // 2
    return np.asarray(im.crop((l, t, l + size, t + size)), dtype=np.float32) / 255.0

def hsv(x):
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mx, mn = x.max(-1), x.min(-1)
    d = mx - mn + 1e-6
    h = np.where(mx == r, (g - b) / d % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) / 6.0
    s = d / (mx + 1e-6)
    return h, s, mx

def colour(x, grid=2):
    h, s, v = hsv(x)
    hb = np.minimum((h * 12).astype(int), 11)
    sb = np.minimum((s * 3).astype(int), 2)
    vb = np.minimum((v * 3).astype(int), 2)
    code = hb * 9 + sb * 3 + vb
    out = [np.bincount(code.ravel(), minlength=108) / code.size]
    n = x.shape[0] // grid
    for i in range(grid):
        for j in range(grid):
            c = code[i * n:(i + 1) * n, j * n:(j + 1) * n]
            out.append(np.bincount(c.ravel(), minlength=108) / c.size)
    return np.concatenate(out)

def hog(x, cell=16, bins=12):
    g = x.mean(-1)
    gx = np.zeros_like(g); gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1] = g[2:] - g[:-2]
    mag = np.hypot(gx, gy)
    ang = (np.arctan2(gy, gx) % np.pi) / np.pi * bins
    b = np.minimum(ang.astype(int), bins - 1)
    H, W = g.shape
    ch, cw = H // cell, W // cell
    cells = np.zeros((ch, cw, bins))
    for i in range(ch):
        for j in range(cw):
            m = mag[i * cell:(i + 1) * cell, j * cell:(j + 1) * cell].ravel()
            k = b[i * cell:(i + 1) * cell, j * cell:(j + 1) * cell].ravel()
            cells[i, j] = np.bincount(k, weights=m, minlength=bins)
    # block-normalised 2x2 cells, plus a whole-image and 2x2 pyramid summary
    blocks = []
    for i in range(ch - 1):
        for j in range(cw - 1):
            v = cells[i:i + 2, j:j + 2].ravel()
            blocks.append(v / (np.linalg.norm(v) + 1e-6))
    blocks = np.array(blocks)
    pyr = [cells.sum((0, 1))]
    for a in (slice(0, ch // 2), slice(ch // 2, ch)):
        for c in (slice(0, cw // 2), slice(cw // 2, cw)):
            pyr.append(cells[a, c].sum((0, 1)))
    pyr = np.concatenate([p / (p.sum() + 1e-6) for p in pyr])
    return np.concatenate([blocks.ravel(), pyr])

def lbp(x):
    g = x.mean(-1)
    c = g[1:-1, 1:-1]
    code = np.zeros_like(c, dtype=np.int32)
    for k, (dy, dx) in enumerate([(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]):
        code |= ((g[1 + dy:g.shape[0] - 1 + dy, 1 + dx:g.shape[1] - 1 + dx] >= c).astype(np.int32) << k)
    h = np.bincount(code.ravel(), minlength=256).astype(np.float64)
    return h / h.sum()

def describe(path):
    x = load(path)
    f = np.concatenate([colour(x), hog(x), lbp(x)])
    return np.sqrt(np.abs(f)) * np.sign(f)   # power normalisation
