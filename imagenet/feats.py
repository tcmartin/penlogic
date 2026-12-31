"""Local descriptors for one image, numpy + OpenCV only (no neural network).

decode(): JPEG bytes -> RGB float32 image, shorter side SIDE pixels (DCT-domain downscale first).
sift(): dense SIFT-like gradient histograms (4x4 cells x 8 orientations = 128), several cell sizes, RootSIFT.
color(): 4x4 cells x (mean, std) of 3 opponent colour channels = 96 dims (Perronnin et al. 2010 style).
Both return (descriptors, xy) where xy is the patch centre in [-0.5, 0.5] for spatial augmentation."""
import io, numpy as np, cv2
from PIL import Image

cv2.setNumThreads(1)
SIDE = 160          # shorter side after resize
MAXLONG = 2.0       # longer side capped at MAXLONG * SIDE (centre crop)
STEP = 4            # grid step in pixels
CELLS = (4, 6, 8)   # SIFT cell sizes (descriptor covers 4 cells x 4 cells)


def decode(b, side=None):
    return decode_u8(b, side).astype(np.float32) / 255.0


def decode_u8(b, side=None):
    side = side or SIDE
    im = Image.open(io.BytesIO(b))
    im.draft("RGB", (side, side))
    im = im.convert("RGB")
    w, h = im.size
    s = side / min(w, h)
    nw, nh = max(side, round(w * s)), max(side, round(h * s))
    a = cv2.resize(np.asarray(im), (nw, nh), interpolation=cv2.INTER_AREA)
    L = int(MAXLONG * side)
    if nh > L:
        o = (nh - L) // 2; a = a[o:o + L]
    if nw > L:
        o = (nw - L) // 2; a = a[:, o:o + L]
    return np.ascontiguousarray(a)


def _grid(H, W, half):
    ys = np.arange(half, H - half + 1, STEP)
    xs = np.arange(half, W - half + 1, STEP)
    return ys, xs


def _xy(ys, xs, H, W):
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    return np.stack([xx.ravel() / W - 0.5, yy.ravel() / H - 0.5], 1).astype(np.float32)


def sift(img):
    g = img @ np.array([0.299, 0.587, 0.114], np.float32)
    H, W = g.shape
    out, pos = [], []
    for c in CELLS:
        gs = cv2.GaussianBlur(g, (0, 0), c / 6.0 * 1.0 + 0.5)
        gx = cv2.Sobel(gs, cv2.CV_32F, 1, 0, ksize=1)
        gy = cv2.Sobel(gs, cv2.CV_32F, 0, 1, ksize=1)
        mag = np.sqrt(gx * gx + gy * gy)
        ang = (np.arctan2(gy, gx) % (2 * np.pi)) * (8 / (2 * np.pi))
        lo = np.floor(ang).astype(np.int32) % 8
        w = ang - np.floor(ang)
        O = np.zeros((8, H, W), np.float32)
        for k in range(8):
            O[k] = mag * ((lo == k) * (1 - w) + (lo == (k - 1) % 8) * w)
        # triangle-weighted pooling over a cell (box filter applied twice ~ bilinear binning)
        P = np.stack([cv2.blur(cv2.blur(O[k], (c, c)), (c, c)) for k in range(8)])
        half = 2 * c
        ys, xs = _grid(H, W, half)
        if len(ys) == 0 or len(xs) == 0:
            continue
        offs = ((np.arange(4) - 1.5) * c).astype(np.int32)
        parts = []
        for oy in offs:
            for ox in offs:
                parts.append(P[:, np.clip(ys + oy, 0, H - 1)][:, :, np.clip(xs + ox, 0, W - 1)])
        D = np.stack(parts, 0)  # 16, 8, ny, nx
        D = D.reshape(128, -1).T
        out.append(D); pos.append(_xy(ys, xs, H, W))
    D = np.concatenate(out); xy = np.concatenate(pos)
    D = np.maximum(D, 0); n1 = D.sum(1, keepdims=True)
    D = np.sqrt(D / (n1 + 1e-3 * np.median(n1) + 1e-6))     # RootSIFT, weak patches stay small
    return D.astype(np.float32), xy


def color(img, c=6):
    # opponent colour channels
    R, G, B = img[..., 0], img[..., 1], img[..., 2]
    ch = [(R + G + B) / 3, (R - G) / 2, (R + G - 2 * B) / 4]
    H, W = R.shape
    half = 2 * c
    ys, xs = _grid(H, W, half)
    offs = ((np.arange(4) - 1.5) * c).astype(np.int32)
    yi = [np.clip(ys + o, 0, H - 1) for o in offs]
    xi = [np.clip(xs + o, 0, W - 1) for o in offs]
    parts = []
    for x in ch:
        m = cv2.blur(x, (c, c)); m2 = cv2.blur(x * x, (c, c))
        s = np.sqrt(np.maximum(m2 - m * m, 0))
        for M in (m, s):
            for a in yi:
                Ma = M[a]
                for b in xi:
                    parts.append(Ma[:, b])
    D = np.stack(parts, 0).reshape(96, -1).T
    return D[:, _CPERM].astype(np.float32), _xy(ys, xs, H, W)


# reorder colour dims to tfeats.color's layout: (cell = 4*row + col) * 6 + (channel * 2 + mean/std)
_CPERM = np.array([cm * 16 + cell for cell in range(16) for cm in range(6)])


def patches(img, k=14, step=STEP):
    """Raw k x k colour patches on a grid, each normalised to zero mean and unit contrast (Coates-Ng style)."""
    H, W, _ = img.shape
    v = np.lib.stride_tricks.sliding_window_view(img, (k, k), axis=(0, 1))[::step, ::step]  # ny, nx, 3, k, k
    ny, nx = v.shape[:2]
    P = v.reshape(ny * nx, 3 * k * k)
    P = P - P.mean(1, keepdims=True)
    P = P / np.sqrt(P.var(1, keepdims=True) + 0.01)
    ys = np.arange(ny) * step + k // 2; xs = np.arange(nx) * step + k // 2
    return P.astype(np.float32), _xy(ys, xs, H, W)


SHAPES = {"sq": (160, 160), "land": (160, 212), "port": (212, 160)}


def decode_fixed(b):
    """JPEG bytes -> (bucket name, uint8 RGB array of one of the SHAPES). Centre crop to aspect <= 1.6,
    then resize (with at most ~20% stretch) to the bucket's fixed shape."""
    im = Image.open(io.BytesIO(b))
    im.draft("RGB", (160, 160))
    im = im.convert("RGB")
    w, h = im.size
    a = w / h
    if a > 1.6:
        nw = int(round(1.6 * h)); o = (w - nw) // 2; im = im.crop((o, 0, o + nw, h)); a = 1.6
    elif a < 1 / 1.6:
        nh = int(round(1.6 * w)); o = (h - nh) // 2; im = im.crop((0, o, w, o + nh)); a = 1 / 1.6
    key = "land" if a > 1.15 else "port" if a < 1 / 1.15 else "sq"
    H, W = SHAPES[key]
    return key, cv2.resize(np.asarray(im), (W, H), interpolation=cv2.INTER_AREA)
