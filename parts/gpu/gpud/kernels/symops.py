"""Batched versions of ICL's most expensive grid ops (the vendored arcsolve transforms, arc-freeze-4):
sym_best (symbest_lr/ud/4/8/rot and the PH variants) and majority3 (maj3). Same results as the Python
functions, checked op by op (tests/test_symops.py).

sym_best(g, kind): background = arcsolve's bg_of; foreground points (<= 300); for every candidate centre
(sy, sx) in [cy0-6, cy0+6] x [cx0-6, cx0+6] (doubled coordinates, row-major order) count the symmetry images
that land on foreground cells of the same colour, rejecting centres with any conflicting colour; the first
centre with the most agreements wins if it has at least len(points)//2; then every image that lands on a
background cell takes its source colour, the first writer in (point, image) order winning.
"""
import torch

from ..registry import kernel
from . import arcops

S = arcops.S
PAD = arcops.PAD
PH = arcops.PH
def _images(kind):
    """(a, b) as functions of (Y, X) for arcsolve's _sym_images, as (coef_yY, coef_yX, coef_xY, coef_xX)."""
    if kind == 0:
        return [(1, 0, 0, -1)]
    if kind == 1:
        return [(-1, 0, 0, 1)]
    if kind == 2:
        return [(1, 0, 0, -1), (-1, 0, 0, 1), (-1, 0, 0, -1)]
    if kind == 4:
        return [(0, 1, -1, 0), (-1, 0, 0, -1), (0, -1, 1, 0)]
    return [(1, 0, 0, -1), (-1, 0, 0, 1), (-1, 0, 0, -1), (0, 1, 1, 0), (0, -1, -1, 0), (0, 1, -1, 0), (0, -1, 1, 0)]


def sym_best(X, H, W, kind, ph=False):
    """X uint8 [M, 30, 30] (15 outside), H, W [M] -> (X', ok). ok False where the Python op returns None."""
    dev = X.device
    M = X.shape[0]
    imgs = _images(kind)
    K = len(imgs)
    bg = arcops.bg_of(X, H, W)                                           # [M]
    y, x = arcops._yx(dev)
    valid = arcops.valid_mask(H, W)
    Xl = X.long()
    fg = valid & (Xl != bg.view(-1, 1, 1))
    npts = fg.flatten(1).sum(1)
    yy = y.expand(M, S, S)
    xx = x.expand(M, S, S)
    big = 10 ** 6
    cy0 = torch.where(fg, yy, big).flatten(1).min(1).values + torch.where(fg, yy, -big).flatten(1).max(1).values
    cx0 = torch.where(fg, xx, big).flatten(1).min(1).values + torch.where(fg, xx, -big).flatten(1).max(1).values
    d = torch.arange(-6, 7, device=dev)
    sy = (cy0.view(M, 1, 1) + d.view(1, 13, 1)).expand(M, 13, 13).reshape(M, 169)      # row-major (sy, sx)
    sx = (cx0.view(M, 1, 1) + d.view(1, 1, 13)).expand(M, 13, 13).reshape(M, 169)
    Yd = (2 * yy).reshape(M, 1, S * S) - sy.view(M, 169, 1)                # doubled offsets from the centre
    Xd = (2 * xx).reshape(M, 1, S * S) - sx.view(M, 169, 1)
    src = Xl.reshape(M, 1, S * S)
    fgf = fg.reshape(M, 1, S * S)
    good = torch.zeros(M, 169, dtype=torch.long, device=dev)
    bad = torch.zeros(M, 169, dtype=torch.bool, device=dev)
    flat = Xl.reshape(M, S * S)
    Hv, Wv = H.view(M, 1, 1), W.view(M, 1, 1)
    for (ayY, ayX, axY, axX) in imgs:
        a = ayY * Yd + ayX * Xd
        b = axY * Yd + axX * Xd
        pa, pb = a + sy.view(M, 169, 1), b + sx.view(M, 169, 1)
        par = (pa % 2 == 0) & (pb % 2 == 0)
        p, q = torch.div(pa, 2, rounding_mode="floor"), torch.div(pb, 2, rounding_mode="floor")
        inb = par & (p >= 0) & (p < Hv) & (q >= 0) & (q < Wv)
        tv = torch.gather(flat, 1, (p.clamp(0, S - 1) * S + q.clamp(0, S - 1)).reshape(M, -1)).reshape(M, 169, S * S)
        hit = fgf & inb & (tv != bg.view(M, 1, 1))
        bad |= (hit & (tv != src)).any(2)
        good += (hit & (tv == src)).sum(2)
    score = torch.where(bad, torch.full_like(good, -1), good)
    best = score.argmax(1)                                               # first maximum = first in loop order
    bgood = score.gather(1, best.view(M, 1)).view(M)
    ok = (npts > 0) & (npts <= 300) & (bgood >= 0) & (bgood >= torch.div(npts, 2, rounding_mode="floor"))
    # completion at the chosen centre: first writer in (point, image) order wins each background cell
    bsy = sy.gather(1, best.view(M, 1)).view(M, 1)
    bsx = sx.gather(1, best.view(M, 1)).view(M, 1)
    Yb = (2 * yy).reshape(M, S * S) - bsy
    Xb = (2 * xx).reshape(M, S * S) - bsx
    NOW = K * S * S
    writer = torch.full((M, S * S + 1), NOW, dtype=torch.long, device=dev)
    pt_order = torch.arange(S * S, device=dev).view(1, S * S)                # row-major point order
    for k, (ayY, ayX, axY, axX) in enumerate(imgs):
        a = ayY * Yb + ayX * Xb
        b = axY * Yb + axX * Xb
        pa, pb = a + bsy, b + bsx
        par = (pa % 2 == 0) & (pb % 2 == 0)
        p, q = torch.div(pa, 2, rounding_mode="floor"), torch.div(pb, 2, rounding_mode="floor")
        inb = par & (p >= 0) & (p < H.view(M, 1)) & (q >= 0) & (q < W.view(M, 1))
        tgt = (p.clamp(0, S - 1) * S + q.clamp(0, S - 1))
        tv = torch.gather(flat, 1, tgt)
        w = fg.reshape(M, S * S) & inb & (tv == bg.view(M, 1))
        key = torch.where(w, pt_order * K + k, torch.full_like(tgt, NOW))
        writer.scatter_reduce_(1, torch.where(w, tgt, torch.full_like(tgt, S * S)), key, reduce="amin")
    writer = writer[:, :S * S]
    wrote = writer < NOW
    src_cell = torch.div(writer.clamp(max=NOW - 1), K, rounding_mode="floor")
    colour = torch.gather(flat, 1, src_cell)
    out = torch.where(wrote, torch.full_like(flat, PH) if ph else colour, flat).to(torch.uint8).view(M, S, S)
    out, H2, W2, ok2 = arcops.finish(out, H, W, ok)
    return out, ok2


def majority3(X, H, W):
    """Each cell becomes the strict majority colour of its in-grid 3x3 neighbourhood, if there is one."""
    dev = X.device
    M = X.shape[0]
    valid = arcops.valid_mask(H, W)
    Xl = torch.where(valid, X.long(), torch.full_like(X.long(), -1))
    P = torch.nn.functional.pad(Xl, (1, 1, 1, 1), value=-1)
    best_c = torch.zeros(M, S, S, dtype=torch.long, device=dev)
    best_n = torch.zeros(M, S, S, dtype=torch.long, device=dev)
    total = torch.zeros(M, S, S, dtype=torch.long, device=dev)
    for c in range(16):
        n = torch.zeros(M, S, S, dtype=torch.long, device=dev)
        for a in range(3):
            for b in range(3):
                n += (P[:, a:a + S, b:b + S] == c).long()
        total += n
        upd = n > best_n
        best_c = torch.where(upd, c, best_c)
        best_n = torch.where(upd, n, best_n)
    out = torch.where(2 * best_n > total, best_c, X.long()).to(torch.uint8)
    return arcops.finish(out, H, W, torch.ones_like(H, dtype=torch.bool))[0], torch.ones_like(H, dtype=torch.bool)


ICL_OPS = {"arc:symbest_lr": lambda X, H, W: sym_best(X, H, W, 0), "arc:symbest_ud": lambda X, H, W: sym_best(X, H, W, 1),
           "arc:symbest_4": lambda X, H, W: sym_best(X, H, W, 2), "arc:symbest_8": lambda X, H, W: sym_best(X, H, W, 3),
           "arc:symbest_rot": lambda X, H, W: sym_best(X, H, W, 4),
           "arc:symbest_rotph": lambda X, H, W: sym_best(X, H, W, 4, True), "arc:maj3": majority3}


@kernel("grids.icl_apply")
def icl_apply(ctx, p, X, H, W):
    """Apply one of ICL's ported grid ops (params op, a key of symops.ICL_OPS) to many grids.
    returns X' uint8 [n, 30, 30], ok [n] (False where the Python op returns None)."""
    fn = ICL_OPS[p["op"]]
    outs = []

    def body(s, e):
        Hs, Ws = ctx.t(H[s:e]), ctx.t(W[s:e])
        xo, ok = fn(ctx.t(X[s:e]), Hs, Ws)
        if p.get("icl_wrap", True):      # ICL's wrapper returns None for any colour above 9
            ok = ok & ~((xo > 9) & arcops.valid_mask(Hs, Ws)).flatten(1).any(1)
        outs.append((ctx.np(xo), ctx.np(ok)))
    # sym_best holds [rows, 169, 900] int64 temporaries (~1.2 MB per row per live tensor)
    ctx.run_chunks(len(X), body, est=169 * S * S * 8 * 16)
    ctx.items += len(X)
    import numpy as np
    return {}, [np.concatenate([o[0] for o in outs]), np.concatenate([o[1] for o in outs])]
