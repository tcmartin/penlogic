"""Dense SIFT-like and colour descriptors in torch, batched (runs on CPU or GPU; plain filtering arithmetic).

Images are decoded on CPU (feats.decode_fixed) to one of three fixed shapes so a batch shares one shape:
  square-ish (aspect < 1.15): 160 x 160;  landscape: 160 x 212;  portrait: 212 x 160
(the centre is cropped to aspect at most 1.6 first, so the stretch is at most about 20%).

sift():  4x4 cells x 8 orientations = 128 dims, cell sizes 4, 6, 8 px, grid step 4 px, RootSIFT.
color(): 4x4 cells x (mean, std) of 3 opponent colour channels = 96 dims, cell 6 px.
Both return D (B, T, dim) and xy (T, 2) patch centres in [-0.5, 0.5]."""
import math, numpy as np, torch
import torch.nn.functional as F

STEP = 4
CELLS = (4, 6, 8)
GRAY = (0.299, 0.587, 0.114)


_CONST = {}


def _const(v, dev):
    """Cached device constants (a CUDA graph cannot copy from the host while it is being captured)."""
    k = (v, str(dev))
    if k not in _CONST:
        _CONST[k] = torch.tensor(v, device=dev)
    return _CONST[k]


def _pad(x, l, r):
    """reflect-101 padding (OpenCV default border) on the last two dims of (B, C, H, W)."""
    return F.pad(x, (l, r, l, r), mode="reflect")


def _gauss(x, sigma):
    r = max(1, int(math.ceil(3 * sigma)))
    t = torch.arange(-r, r + 1, dtype=x.dtype, device=x.device)
    k = torch.exp(-0.5 * (t / sigma) ** 2); k = k / k.sum()
    C = x.shape[1]
    y = _pad(x, r, r)
    y = F.conv2d(y, k.view(1, 1, 1, -1).expand(C, 1, 1, -1).contiguous(), groups=C)
    return F.conv2d(y, k.view(1, 1, -1, 1).expand(C, 1, -1, 1).contiguous(), groups=C)


def _box(x, c):
    """c x c mean filter, window [i - c//2, i + (c-1)//2] like OpenCV's centred anchor."""
    l = c // 2; r = c - 1 - l
    return F.avg_pool2d(_pad(x, l, r), c, stride=1)


def _grid(H, W, half, dev):
    return (torch.arange(half, H - half + 1, STEP, device=dev), torch.arange(half, W - half + 1, STEP, device=dev))


def _xy(ys, xs, H, W):
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx.reshape(-1) / W - 0.5, yy.reshape(-1) / H - 0.5], 1).float()


def _sample(P, ys, xs, c, H, W):
    """P: (B, C, H, W) pooled maps -> (B, ny*nx, 16*C) from a 4x4 grid of cells of size c around each point."""
    offs = [int(v) for v in ((np.arange(4) - 1.5) * c).astype(np.int32)]
    parts = []
    for oy in offs:
        Py = P[:, :, (ys + oy).clamp(0, H - 1)]
        for ox in offs:
            parts.append(Py[:, :, :, (xs + ox).clamp(0, W - 1)])
    D = torch.stack(parts, 1)                       # B, 16, C, ny, nx
    B = P.shape[0]
    return D.reshape(B, 16 * P.shape[1], -1).transpose(1, 2)


def to_tensor(a, dev):
    """uint8 (B, H, W, 3) numpy -> float (B, H, W, 3) in [0, 1] on dev."""
    return torch.from_numpy(a).to(dev).float().div_(255.0)


def sift(img):
    g = (img * _const(GRAY, img.device)).sum(3)[:, None]      # B, 1, H, W
    B, _, H, W = g.shape
    out, pos = [], []
    for c in CELLS:
        gs = _gauss(g, c / 6.0 + 0.5)
        p = _pad(gs, 1, 1)[:, 0]
        gx = p[:, 1:-1, 2:] - p[:, 1:-1, :-2]
        gy = p[:, 2:, 1:-1] - p[:, :-2, 1:-1]
        mag = torch.sqrt(gx * gx + gy * gy)
        ang = torch.remainder(torch.atan2(gy, gx), 2 * math.pi) * (8 / (2 * math.pi))
        fl = torch.floor(ang)
        w = ang - fl
        lo = fl.long() % 8
        O = torch.zeros(B, 8, H, W, device=img.device)
        O.scatter_add_(1, lo[:, None], (mag * (1 - w))[:, None])
        O.scatter_add_(1, ((lo + 1) % 8)[:, None], (mag * w)[:, None])
        P = _box(_box(O, c), c)
        ys, xs = _grid(H, W, 2 * c, img.device)
        out.append(_sample(P, ys, xs, c, H, W)); pos.append(_xy(ys, xs, H, W))
        del O, P
    D = torch.cat(out, 1).clamp_min(0); xy = torch.cat(pos)
    n1 = D.sum(2, keepdim=True)
    med = n1.median(1, keepdim=True).values
    D = torch.sqrt(D / (n1 + 1e-3 * med + 1e-6))      # RootSIFT
    return D, xy


def color(img, c=6):
    R, G, Bl = img[..., 0], img[..., 1], img[..., 2]
    ch = torch.stack([(R + G + Bl) / 3, (R - G) / 2, (R + G - 2 * Bl) / 4], 1)   # B, 3, H, W
    B, _, H, W = ch.shape
    m = _box(ch, c); m2 = _box(ch * ch, c)
    s = torch.sqrt((m2 - m * m).clamp_min(0))
    M = torch.stack([m, s], 2).reshape(B, 6, H, W)
    ys, xs = _grid(H, W, 2 * c, img.device)
    return _sample(M, ys, xs, c, H, W), _xy(ys, xs, H, W)
