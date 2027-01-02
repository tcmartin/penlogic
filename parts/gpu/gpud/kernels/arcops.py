"""Batched grid transforms on the GPU (PyTorch), exact mirrors of a subset of arcsolve/transforms.py.

Copied from penlogic branch `arc`, arc/gpu/tdsl.py at e42b077 (the ARC agent's 46 ops, checked against the
CPU transforms by its gpu/verify.py). Change here: fill_enclosed checks for convergence every 8 steps
instead of every step (one host sync per 8 flood steps). Keep in step with the agent's file by re-copying.

A batch is (X, H, W): X uint8 [M, 30, 30] (cells outside the grid hold PAD), H and W int64 [M].
Every op returns (X', H', W', ok) where ok marks results the CPU transform would also produce (it
returns None, or a grid over 30 x 30, where ok is False). Placeholder colour 10 (PH) is kept as 10.

This is plain array code, not a neural network: the GPU is used as a fast vector machine to score many
candidate programs on many grids at once.
"""
import torch

S = 30
PAD = 15
PH = 10


def _yx(dev):
    y = torch.arange(S, device=dev).view(1, S, 1)
    x = torch.arange(S, device=dev).view(1, 1, S)
    return y, x


def valid_mask(H, W):
    y, x = _yx(H.device)
    return (y < H.view(-1, 1, 1)) & (x < W.view(-1, 1, 1))


def finish(X, H, W, ok):
    ok = ok & (H >= 1) & (W >= 1) & (H <= S) & (W <= S)
    m = valid_mask(H.clamp(0, S), W.clamp(0, S))
    X = torch.where(m, X, torch.full_like(X, PAD))
    return X, H.clamp(0, S), W.clamp(0, S), ok


def gather(X, sy, sx):
    """out[m, y, x] = X[m, sy[m, y, x], sx[m, y, x]] (indices clamped; caller masks invalid cells)."""
    M = X.shape[0]
    sy = sy.clamp(0, S - 1)
    sx = sx.clamp(0, S - 1)
    flat = (sy * S + sx).view(M, -1)
    return torch.gather(X.view(M, -1), 1, flat).view(M, S, S)


def color_stats(X, H, W):
    M = X.shape[0]
    v = valid_mask(H, W)
    Xl = X.long().view(M, -1)
    cnt = torch.zeros(M, 16, device=X.device, dtype=torch.long)
    cnt.scatter_add_(1, Xl, v.view(M, -1).long())
    cnt[:, PAD] = 0
    first = torch.full((M, 16), S * S, device=X.device, dtype=torch.long)
    idx = torch.arange(S * S, device=X.device).view(1, -1).expand(M, -1)
    idx = torch.where(v.view(M, -1), idx, torch.full_like(idx, S * S))
    first.scatter_reduce_(1, Xl, idx, reduce="amin")
    return cnt, first


def color_rank(X, H, W, rank):
    """The rank-th most common non-background colour (counts.most_common order), and whether it exists."""
    cnt, first = color_stats(X, H, W)
    bg = bg_of(X, H, W)
    key = cnt * (S * S + 1) - first
    absent = (cnt == 0)
    absent.scatter_(1, bg.view(-1, 1), True)
    key = torch.where(absent, torch.full_like(key, -10 ** 9), key)
    order = torch.sort(key, dim=1, descending=True, stable=True).indices
    n = (~absent).sum(1)
    if rank >= 0:
        ok = n > rank
        c = order[:, rank]
    else:
        ok = n >= 1
        c = torch.gather(order, 1, (n - 1).clamp(min=0).view(-1, 1)).view(-1)
    return c, ok, bg


def bg_of(X, H, W):
    """0 if colour 0 covers at least 20% of the grid, else the most common colour (ties: first seen)."""
    M = X.shape[0]
    v = valid_mask(H, W)
    Xl = X.long().view(M, -1)
    cnt = torch.zeros(M, 16, device=X.device, dtype=torch.long)
    cnt.scatter_add_(1, Xl, v.view(M, -1).long())
    cnt[:, PAD] = 0
    total = (H * W)
    first = torch.full((M, 16), S * S, device=X.device, dtype=torch.long)
    idx = torch.arange(S * S, device=X.device).view(1, -1).expand(M, -1)
    idx = torch.where(v.view(M, -1), idx, torch.full_like(idx, S * S))
    first.scatter_reduce_(1, Xl, idx, reduce="amin")
    key = cnt * (S * S + 1) - first        # more cells first, then earlier first occurrence
    key[:, PAD] = -10 ** 9
    best = key.argmax(1)
    zero_ok = cnt[:, 0] * 5 >= total
    return torch.where(zero_ok, torch.zeros_like(best), best)


# ---------------------------------------------------------------- geometry

def rot90(X, H, W):          # clockwise: out[y][x] = g[h-1-x][y], shape (w, h)
    y, x = _yx(X.device)
    return finish(gather(X, H.view(-1, 1, 1) - 1 - x, y.expand(X.shape[0], S, S)), W, H, torch.ones_like(H, dtype=torch.bool))


def rot180(X, H, W):
    y, x = _yx(X.device)
    return finish(gather(X, H.view(-1, 1, 1) - 1 - y, W.view(-1, 1, 1) - 1 - x), H, W, torch.ones_like(H, dtype=torch.bool))


def rot270(X, H, W):         # out[y][x] = g[x][w-1-y], shape (w, h)
    y, x = _yx(X.device)
    return finish(gather(X, x.expand(X.shape[0], S, S), W.view(-1, 1, 1) - 1 - y), W, H, torch.ones_like(H, dtype=torch.bool))


def fliplr(X, H, W):
    y, x = _yx(X.device)
    return finish(gather(X, y.expand(X.shape[0], S, S), W.view(-1, 1, 1) - 1 - x), H, W, torch.ones_like(H, dtype=torch.bool))


def flipud(X, H, W):
    y, x = _yx(X.device)
    return finish(gather(X, H.view(-1, 1, 1) - 1 - y, x.expand(X.shape[0], S, S)), H, W, torch.ones_like(H, dtype=torch.bool))


def transpose(X, H, W):
    return finish(X.transpose(1, 2).contiguous(), W, H, torch.ones_like(H, dtype=torch.bool))


def antiT(X, H, W):
    return rot180(*transpose(X, H, W)[:3])


# ---------------------------------------------------------------- size changes

def upscale(k):
    def f(X, H, W):
        y, x = _yx(X.device)
        M = X.shape[0]
        return finish(gather(X, (y // k).expand(M, S, S), (x // k).expand(M, S, S)), H * k, W * k, (H * k <= S) & (W * k <= S))
    return f


def tile(a, b):
    def f(X, H, W):
        y, x = _yx(X.device)
        return finish(gather(X, y % H.view(-1, 1, 1), x % W.view(-1, 1, 1)), H * a, W * b, (H * a <= S) & (W * b <= S))
    return f


def mirror_h(rev=False):
    def f(X, H, W):
        y, x = _yx(X.device)
        Wv = W.view(-1, 1, 1)
        sx = torch.where(x < Wv, x, 2 * Wv - 1 - x)
        if rev:
            sx = torch.where(x < Wv, Wv - 1 - x, x - Wv)
        return finish(gather(X, y.expand(X.shape[0], S, S), sx), H, 2 * W, 2 * W <= S)
    return f


def mirror_v(rev=False):
    def f(X, H, W):
        y, x = _yx(X.device)
        Hv = H.view(-1, 1, 1)
        sy = torch.where(y < Hv, y, 2 * Hv - 1 - y)
        if rev:
            sy = torch.where(y < Hv, Hv - 1 - y, y - Hv)
        return finish(gather(X, sy, x.expand(X.shape[0], S, S)), 2 * H, W, 2 * H <= S)
    return f


def mirror_4(X, H, W):
    r = mirror_h()(X, H, W)
    r2 = mirror_v()(*r[:3])
    return r2[0], r2[1], r2[2], r[3] & r2[3]


def half(which):
    def f(X, H, W):
        y, x = _yx(X.device)
        M = X.shape[0]
        if which == 0:
            return finish(X.clone(), H // 2, W, H >= 2)
        if which == 1:
            return finish(gather(X, y + (H.view(-1, 1, 1) + 1) // 2, x.expand(M, S, S)), H - (H + 1) // 2, W, H >= 2)
        if which == 2:
            return finish(X.clone(), H, W // 2, W >= 2)
        return finish(gather(X, y.expand(M, S, S), x + (W.view(-1, 1, 1) + 1) // 2), H, W - (W + 1) // 2, W >= 2)
    return f


def crop_nonbg(use_zero=False):
    def f(X, H, W):
        y, x = _yx(X.device)
        M = X.shape[0]
        bg = torch.zeros(M, dtype=torch.long, device=X.device) if use_zero else bg_of(X, H, W)
        nb = (X.long() != bg.view(-1, 1, 1)) & (X != PAD)
        rows = nb.any(2)
        cols = nb.any(1)
        ar = torch.arange(S, device=X.device).view(1, -1)
        big = S + 1
        y0 = torch.where(rows, ar, big).min(1).values
        y1 = torch.where(rows, ar, -1).max(1).values + 1
        x0 = torch.where(cols, ar, big).min(1).values
        x1 = torch.where(cols, ar, -1).max(1).values + 1
        ok = rows.any(1)
        out = gather(X, y + y0.view(-1, 1, 1), x + x0.view(-1, 1, 1))
        return finish(out, torch.where(ok, y1 - y0, 1), torch.where(ok, x1 - x0, 1), ok)
    return f


# ---------------------------------------------------------------- content

def gravity(d):
    """d=0 down, 1 up, 2 right, 3 left: non-background cells slide, keeping their order."""
    def f(X, H, W):
        if d >= 2:
            Xt, Ht, Wt, _ = transpose(X, H, W)
            r = gravity(d - 2)(Xt, Ht, Wt)
            return transpose(*r[:3])
        M = X.shape[0]
        bg = bg_of(X, H, W)
        y, x = _yx(X.device)
        nonbg = (X.long() != bg.view(-1, 1, 1)) & (X != PAD)
        inside = y < H.view(-1, 1, 1)
        yy = y.expand(M, S, S)
        if d == 0:   # background first, then non-background cells in order, padding last
            key = torch.where(inside, torch.where(nonbg, 100 + yy, yy), 1000 + yy)
        else:
            key = torch.where(inside, torch.where(nonbg, yy, 100 + yy), 1000 + yy)
        order = torch.sort(key, dim=1, stable=True).indices
        out = torch.gather(X, 1, order)
        return finish(out, H, W, torch.ones_like(H, dtype=torch.bool))
    return f


def fill_enclosed(X, H, W):
    """Background regions (4-connected) not touching the border become PH."""
    M = X.shape[0]
    bg = bg_of(X, H, W)
    y, x = _yx(X.device)
    v = valid_mask(H, W)
    isbg = (X.long() == bg.view(-1, 1, 1)) & v
    border = (y == 0) | (x == 0) | (y == H.view(-1, 1, 1) - 1) | (x == W.view(-1, 1, 1) - 1)
    reach = isbg & border
    for it in range(S * S):
        p = torch.nn.functional.pad(reach.unsqueeze(1), (1, 1, 1, 1))
        nb = (p[:, :, :-2, 1:-1] | p[:, :, 2:, 1:-1] | p[:, :, 1:-1, :-2] | p[:, :, 1:-1, 2:]).squeeze(1)
        new = reach | (nb & isbg)
        if it % 8 == 7 and torch.equal(new, reach):
            break
        reach = new
    out = torch.where(isbg & ~reach, torch.full_like(X, PH), X)
    return finish(out, H, W, torch.ones_like(H, dtype=torch.bool))


def keep_color(rank):
    def f(X, H, W):
        c, ok, bg = color_rank(X, H, W, rank)
        keep = (X.long() == c.view(-1, 1, 1)) | (X == PAD)
        out = torch.where(keep, X, bg.view(-1, 1, 1).to(X.dtype).expand_as(X))
        return finish(out, H, W, ok)
    return f


def remove_color(rank):
    def f(X, H, W):
        c, ok, bg = color_rank(X, H, W, rank)
        rm = X.long() == c.view(-1, 1, 1)
        out = torch.where(rm, bg.view(-1, 1, 1).to(X.dtype).expand_as(X), X)
        return finish(out, H, W, ok)
    return f


def outline(X, H, W):
    """Interior cells of each object (all 8 neighbours the same non-background colour) become PH."""
    bg = bg_of(X, H, W)
    y, x = _yx(X.device)
    v = valid_mask(H, W)
    Xi = torch.where(v, X.long(), torch.full_like(X.long(), -1))
    p = torch.nn.functional.pad(Xi, (1, 1, 1, 1), value=-1)
    same = torch.ones_like(v)
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            if a or b:
                same = same & (p[:, 1 + a:1 + a + S, 1 + b:1 + b + S] == Xi)
    inner = same & v & (Xi != bg.view(-1, 1, 1)) & (y >= 1) & (x >= 1) & (y < H.view(-1, 1, 1) - 1) & (x < W.view(-1, 1, 1) - 1)
    return finish(torch.where(inner, torch.full_like(X, PH), X), H, W, torch.ones_like(H, dtype=torch.bool))


def kron(inv):
    def f(X, H, W):
        bg = bg_of(X, H, W)
        y, x = _yx(X.device)
        M = X.shape[0]
        Hv, Wv = H.view(-1, 1, 1), W.view(-1, 1, 1)
        Y, Xc = y // Hv.clamp(min=1), x // Wv.clamp(min=1)
        yy, xx = y % Hv.clamp(min=1), x % Wv.clamp(min=1)
        big = gather(X, Y, Xc)
        small = gather(X, yy, xx)
        on = (big.long() != bg.view(-1, 1, 1)) != inv
        out = torch.where(on, small, bg.view(-1, 1, 1).to(X.dtype).expand_as(X))
        return finish(out, H * H, W * W, (H * H <= S) & (W * W <= S))
    return f


def symmetrize(kind):
    fs = {0: [fliplr], 1: [flipud], 2: [fliplr, flipud, rot180], 3: [transpose], 4: [rot90, rot180, rot270],
          5: [fliplr, flipud, rot180, transpose, rot90, rot270, antiT]}[kind]

    def f(X, H, W):
        bg = bg_of(X, H, W).view(-1, 1, 1).to(X.dtype)
        out = X.clone()
        ok = torch.ones_like(H, dtype=torch.bool)
        for t in fs:
            Z, Hz, Wz, _ = t(X, H, W)
            ok = ok & (Hz == H) & (Wz == W)
            take = (out == bg) & (Z != bg) & (Z != PAD)
            out = torch.where(take, Z, out)
        return finish(out, H, W, ok)
    return f


def halo(diag):
    def f(X, H, W):
        bg = bg_of(X, H, W).view(-1, 1, 1)
        v = valid_mask(H, W)
        src = (X.long() != bg) & (X != PH) & v
        p = torch.nn.functional.pad(src.float().unsqueeze(1), (1, 1, 1, 1))
        nb = [(0, 1), (2, 1), (1, 0), (1, 2)] + ([(0, 0), (0, 2), (2, 0), (2, 2)] if diag else [])
        acc = sum(p[:, :, a:a + S, b:b + S] for a, b in nb).squeeze(1) > 0
        out = torch.where((X.long() == bg) & v & acc, torch.full_like(X, 11), X)
        return finish(out, H, W, torch.ones_like(H, dtype=torch.bool))
    return f


OPS = [
    ("rot90", rot90), ("rot180", rot180), ("rot270", rot270), ("fliplr", fliplr), ("flipud", flipud),
    ("T", transpose), ("antiT", antiT), ("crop_nonbg", crop_nonbg()), ("crop_non0", crop_nonbg(True)),
    ("up2", upscale(2)), ("up3", upscale(3)), ("tile2x2", tile(2, 2)), ("tile1x2", tile(1, 2)), ("tile2x1", tile(2, 1)),
    ("tile3x3", tile(3, 3)), ("tile1x3", tile(1, 3)), ("tile3x1", tile(3, 1)),
    ("mirror_h", mirror_h()), ("mirror_v", mirror_v()), ("mirror_4", mirror_4), ("mirror_h_rev", mirror_h(True)),
    ("mirror_v_rev", mirror_v(True)), ("top", half(0)), ("bottom", half(1)), ("left", half(2)), ("right", half(3)),
    ("grav_d", gravity(0)), ("grav_u", gravity(1)), ("grav_r", gravity(2)), ("grav_l", gravity(3)),
    ("fill_enclosed", fill_enclosed),
    ("keep_c0", keep_color(0)), ("keep_c1", keep_color(1)), ("keep_clast", keep_color(-1)), ("rm_c0", remove_color(0)),
    ("rm_clast", remove_color(-1)), ("outline", outline), ("kron", kron(False)), ("kron_inv", kron(True)),
    ("sym_lr", symmetrize(0)), ("sym_ud", symmetrize(1)), ("sym_4", symmetrize(2)), ("sym_rot", symmetrize(4)),
    ("sym_8", symmetrize(5)), ("halo8", halo(True)), ("halo4", halo(False)),
]


def to_batch(grids, dev):
    M = len(grids)
    X = torch.full((M, S, S), PAD, dtype=torch.uint8)
    H = torch.zeros(M, dtype=torch.long)
    W = torch.zeros(M, dtype=torch.long)
    for i, g in enumerate(grids):
        h, w = len(g), len(g[0])
        X[i, :h, :w] = torch.tensor(g, dtype=torch.uint8)
        H[i], W[i] = h, w
    return X.to(dev), H.to(dev), W.to(dev)


def from_batch(X, H, W, i):
    h, w = int(H[i]), int(W[i])
    return tuple(tuple(int(v) for v in r) for r in X[i, :h, :w].tolist())


def fill_enclosed_fixed(X, H, W, iters=48):
    """fill_enclosed with a fixed number of flood steps (no host sync, so it can sit inside a CUDA graph).
    Also returns, per grid, whether the flood was still spreading (then the caller must use fill_enclosed)."""
    bg = bg_of(X, H, W)
    y, x = _yx(X.device)
    v = valid_mask(H, W)
    isbg = (X.long() == bg.view(-1, 1, 1)) & v
    border = (y == 0) | (x == 0) | (y == H.view(-1, 1, 1) - 1) | (x == W.view(-1, 1, 1) - 1)
    reach = isbg & border

    def step(r):
        p = torch.nn.functional.pad(r.unsqueeze(1), (1, 1, 1, 1))
        nb = (p[:, :, :-2, 1:-1] | p[:, :, 2:, 1:-1] | p[:, :, 1:-1, :-2] | p[:, :, 1:-1, 2:]).squeeze(1)
        return r | (nb & isbg)
    for _ in range(iters):
        reach = step(reach)
    spreading = (step(reach) != reach).flatten(1).any(1)
    out = torch.where(isbg & ~reach, torch.full_like(X, PH), X)
    return finish(out, H, W, torch.ones_like(H, dtype=torch.bool)) + (spreading,)
