"""A larger pool of composable grid primitives (round 2).

Each primitive is grid -> grid (tuple of tuples), returning None when it does not apply. Parametric families are
expanded over small parameter sets. Which of them earn a place (and how cheap they are) is decided from data:
`bench/arc_mine.py` runs the composition solver over the public ARC training tasks (leak-filtered) and turns
usage into costs (`learned_costs`). Nothing here is tuned to any test family.
"""
import numpy as np
from collections import Counter, deque


def A(g):
    return np.array(g, dtype=int)


def T(a):
    a = np.asarray(a)
    if a.ndim != 2 or a.size == 0 or a.shape[0] > 30 or a.shape[1] > 30:
        return None
    return tuple(tuple(int(x) for x in r) for r in a)


def bg_of(a):
    """ARC convention: 0 is the background when present; otherwise the most common colour."""
    if (a == 0).any():
        return 0
    v, c = np.unique(a, return_counts=True)
    return int(v[np.argmax(c)])


from functools import lru_cache


def objects(a, bg=None, diag=True, by_color=True):
    """Connected components of non-background cells: (list of cell arrays, background). Cached per grid."""
    key = (a.tobytes(), a.shape, bg, diag, by_color)
    return _objects_cached(key)


@lru_cache(maxsize=4096)
def _objects_cached(key):
    buf, shape, bg, diag, by_color = key
    a = np.frombuffer(buf, dtype=int).reshape(shape)
    return _objects(a, bg, diag, by_color)


def _objects(a, bg=None, diag=True, by_color=True):
    bg = bg_of(a) if bg is None else bg
    H, W = a.shape
    seen = np.zeros((H, W), bool)
    out = []
    nb = [(1, 0), (-1, 0), (0, 1), (0, -1)] + ([(1, 1), (1, -1), (-1, 1), (-1, -1)] if diag else [])
    for i in range(H):
        for j in range(W):
            if seen[i, j] or a[i, j] == bg:
                continue
            q = deque([(i, j)]); seen[i, j] = True; cells = []
            while q:
                x, y = q.popleft(); cells.append((x, y))
                for dx, dy in nb:
                    u, v = x + dx, y + dy
                    if 0 <= u < H and 0 <= v < W and not seen[u, v] and a[u, v] != bg and (not by_color or a[u, v] == a[i, j]):
                        seen[u, v] = True; q.append((u, v))
            out.append(np.array(cells))
    return out, bg


def _crop_cells(a, cells, bg):
    r0, c0 = cells.min(0); r1, c1 = cells.max(0)
    sub = np.full((r1 - r0 + 1, c1 - c0 + 1), bg)
    for x, y in cells:
        sub[x - r0, y - c0] = a[x, y]
    return sub


def crop_obj(select, by_color=True, keep_box=True):
    def f(g):
        a = A(g)
        objs, bg = objects(a, by_color=by_color)
        if len(objs) < 1:
            return None
        sizes = [len(o) for o in objs]
        if select == "largest":
            if sizes.count(max(sizes)) > 1:
                return None
            o = objs[int(np.argmax(sizes))]
        elif select == "smallest":
            if sizes.count(min(sizes)) > 1:
                return None
            o = objs[int(np.argmin(sizes))]
        elif select in ("top", "bottom", "left", "right"):
            key = {"top": lambda o: o[:, 0].min(), "bottom": lambda o: -o[:, 0].max(), "left": lambda o: o[:, 1].min(),
                   "right": lambda o: -o[:, 1].max()}[select]
            o = min(objs, key=key)
        elif select == "unique_color":
            cols = Counter(int(a[tuple(o[0])]) for o in objs)
            u = [o for o in objs if cols[int(a[tuple(o[0])])] == 1]
            if len(u) != 1:
                return None
            o = u[0]
        elif select == "rare_color":
            cnt = Counter(a[a != bg].ravel().tolist())
            if not cnt:
                return None
            c = min(cnt, key=cnt.get)
            cells = np.argwhere(a == c)
            r0, c0 = cells.min(0); r1, c1 = cells.max(0)
            return T(a[r0:r1 + 1, c0:c1 + 1])
        else:
            return None
        if keep_box:
            r0, c0 = o.min(0); r1, c1 = o.max(0)
            return T(a[r0:r1 + 1, c0:c1 + 1])
        return T(_crop_cells(a, o, bg))
    return f


def crop_all(g):
    a = A(g); bg = bg_of(a)
    ys, xs = np.nonzero(a != bg)
    if len(ys) == 0:
        return None
    return T(a[ys.min():ys.max() + 1, xs.min():xs.max() + 1])


def downscale(k):
    def f(g):
        a = A(g); H, W = a.shape
        if H % k or W % k or H == k and W == k:
            return None
        b = a.reshape(H // k, k, W // k, k)
        if not (b == b[:, :1, :, :1]).all():
            return None
        return T(b[:, 0, :, 0])
    return f


def upscale(k):
    return lambda g: T(np.kron(A(g), np.ones((k, k), int)))


def tile(r, c, mode="plain"):
    def f(g):
        a = A(g)
        rows = []
        for i in range(r):
            row = []
            for j in range(c):
                b = a
                if mode == "mirror":
                    if j % 2:
                        b = b[:, ::-1]
                    if i % 2:
                        b = b[::-1]
                row.append(b)
            rows.append(np.hstack(row))
        return T(np.vstack(rows))
    return f


def self_tile(g):
    """Each non-background cell of the input is replaced by a copy of the input (ARC's 'fractal' pattern)."""
    a = A(g); bg = bg_of(a); H, W = a.shape
    if H * H > 30 or W * W > 30:
        return None
    out = np.full((H * H, W * W), bg)
    for i in range(H):
        for j in range(W):
            if a[i, j] != bg:
                out[i * H:(i + 1) * H, j * W:(j + 1) * W] = a
    return T(out)


def gravity(direction):
    def f(g):
        a = A(g); bg = bg_of(a)
        b = a if direction in ("down", "up") else a.T
        out = np.full_like(b, bg)
        for j in range(b.shape[1]):
            col = [v for v in b[:, j] if v != bg]
            if direction in ("down", "right"):
                out[b.shape[0] - len(col):, j] = col
            else:
                out[:len(col), j] = col
        return T(out if direction in ("down", "up") else out.T)
    return f


def split(g, axis):
    """Two halves along an axis, skipping a one-cell separator line if there is one."""
    a = A(g)
    n = a.shape[axis]
    if n % 2 == 1:
        m = n // 2
        line = a[m] if axis == 0 else a[:, m]
        if len(set(line.tolist())) != 1:
            return None
        return (a[:m], a[m + 1:]) if axis == 0 else (a[:, :m], a[:, m + 1:])
    m = n // 2
    return (a[:m], a[m:]) if axis == 0 else (a[:, :m], a[:, m:])


def halves(axis, op):
    def f(g):
        s = split(g, axis)
        if s is None:
            return None
        x, y = s
        if x.shape != y.shape:
            return None
        bx, by = x != 0, y != 0
        m = {"and": bx & by, "or": bx | by, "xor": bx ^ by, "nor": ~(bx | by), "left_only": bx & ~by, "right_only": by & ~bx}[op]
        return T(m.astype(int))
    return f


def overlay_halves(axis):
    def f(g):
        s = split(g, axis)
        if s is None or s[0].shape != s[1].shape:
            return None
        x, y = s
        return T(np.where(x != 0, x, y))
    return f


def symmetrize(kind):
    """Fill background cells from their mirror image (complete a symmetric picture)."""
    def f(g):
        a = A(g); bg = bg_of(a)
        mirrors = {"lr": [a[:, ::-1]], "ud": [a[::-1]], "both": [a[:, ::-1], a[::-1], a[::-1, ::-1]],
                   "diag": [a.T] if a.shape[0] == a.shape[1] else None}[kind]
        if mirrors is None:
            return None
        out = a.copy()
        for m in mirrors:
            out = np.where(out == bg, m, out)
        return T(out)
    return f


def mask_color(a):
    """The colour painted over part of the picture: the colour whose cells fill their bounding box completely
    (a solid rectangle), the largest such. None if there is none."""
    best = None
    for c in np.unique(a):
        cells = np.argwhere(a == c)
        if len(cells) < 2:
            continue
        r0, c0 = cells.min(0); r1, c1 = cells.max(0)
        if (r1 - r0 + 1) * (c1 - c0 + 1) == len(cells) and len(cells) < a.size // 2:
            if best is None or len(cells) > best[1]:
                best = (int(c), len(cells))
    return None if best is None else best[0]


def repair_symm(kind):
    """Round 3: repair a symmetric picture with a rectangle painted over in a mask colour, taking each masked
    cell from its mirror image(s) (left-right, up-down, both, or the transpose)."""
    def f(g):
        a = A(g)
        c = mask_color(a)
        if c is None:
            return None
        mirrors = {"lr": [a[:, ::-1]], "ud": [a[::-1]], "both": [a[:, ::-1], a[::-1], a[::-1, ::-1]],
                   "diag": [a.T, a[::-1, ::-1].T] if a.shape[0] == a.shape[1] else None}[kind]
        if mirrors is None:
            return None
        out = a.copy()
        for m in mirrors:
            out = np.where((out == c) & (m != c), m, out)
        if (out == c).any():
            return None
        return T(out)
    return f


def keep_largest(g):
    a = A(g); objs, bg = objects(a)
    if not objs:
        return None
    o = max(objs, key=len)
    out = np.full_like(a, bg)
    for x, y in o:
        out[x, y] = a[x, y]
    return T(out)


def remove_small(k):
    def f(g):
        a = A(g); objs, bg = objects(a)
        out = a.copy()
        for o in objs:
            if len(o) <= k:
                for x, y in o:
                    out[x, y] = bg
        return T(out)
    return f


def fill_holes(g):
    """Background cells enclosed by non-background become 1 (a mask; a fitted colour step recolours it)."""
    a = A(g); bg = bg_of(a); H, W = a.shape
    seen = np.zeros((H, W), bool)
    q = deque([(i, j) for i in range(H) for j in range(W) if (i in (0, H - 1) or j in (0, W - 1)) and a[i, j] == bg])
    for p in q:
        seen[p] = True
    while q:
        x, y = q.popleft()
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            u, v = x + dx, y + dy
            if 0 <= u < H and 0 <= v < W and not seen[u, v] and a[u, v] == bg:
                seen[u, v] = True; q.append((u, v))
    free = [c for c in range(1, 10) if c not in a]
    hole = (a == bg) & ~seen
    if not free or not hole.any():
        return None
    # holes get a colour not yet in the grid; a fitted colour map after this step decides the real colour
    return T(np.where(hole, free[-1], a))


def majority_color(g):
    a = A(g); bg = bg_of(a)
    v = a[a != bg]
    if v.size == 0:
        return None
    return ((int(Counter(v.tolist()).most_common(1)[0][0]),),)


def count_objects_row(g):
    a = A(g); objs, bg = objects(a)
    if not objs or len(objs) > 30:
        return None
    c = int(a[tuple(objs[0][0])])
    return (tuple([c] * len(objs)),)


def draw_lines(direction):
    """Extend every non-background cell to the grid edge in a direction (over background)."""
    def f(g):
        a = A(g); bg = bg_of(a); out = a.copy(); H, W = a.shape
        for i in range(H):
            for j in range(W):
                if a[i, j] != bg:
                    for di, dj in {"h": [(0, 1), (0, -1)], "v": [(1, 0), (-1, 0)], "hv": [(0, 1), (0, -1), (1, 0), (-1, 0)],
                                   "down": [(1, 0)], "right": [(0, 1)], "diag": [(1, 1), (-1, -1), (1, -1), (-1, 1)]}[direction]:
                        x, y = i + di, j + dj
                        while 0 <= x < H and 0 <= y < W:
                            if out[x, y] == bg:
                                out[x, y] = a[i, j]
                            x, y = x + di, y + dj
        return T(out)
    return f


def sort_rows_by_count(g):
    a = A(g); bg = bg_of(a)
    return T(a[np.argsort([(r != bg).sum() for r in a], kind="stable")])


def count_features(a):
    """Round 3: counts a task might be about, each with the colour it counts."""
    objs, bg = objects(a)
    feats = {}
    cols = sorted(set(a[a != bg].ravel().tolist()))
    feats["objects"] = (len(objs), int(a[tuple(objs[0][0])]) if objs else 0)
    feats["fg_cells"] = (int((a != bg).sum()), cols[0] if len(cols) == 1 else (cols[0] if cols else 0))
    feats["colors"] = (len(cols), 0)
    for c in cols:
        oc = [o for o in objs if a[tuple(o[0])] == c]
        feats[f"objects_of_{c}"] = (len(oc), c)
        feats[f"cells_of_{c}"] = (int((a == c).sum()), c)
    if objs:
        big = max(objs, key=len)
        feats["largest_size"] = (len(big), int(a[tuple(big[0])]))
    return feats


def fit_count_render(xs, ys):
    """Round 3 fitter: the output is a canvas of fixed shape with k cells filled (in reading order, or as a row /
    column) where k is a count of the input (objects, cells, colours, objects of a colour, ...) and the fill
    colour is the counted colour or a constant. Which count, which layout and which colour are fitted."""
    outs = [A(y) for y in ys]
    shapes = {o.shape for o in outs}
    ins = [A(x) for x in xs]
    fixed_shape = next(iter(shapes)) if len(shapes) == 1 else None
    fs = [count_features(a) for a in ins]
    names = set.intersection(*[set(f) for f in fs]) if fs else set()
    # also features named by colour may exist only in some examples: allow a per-task colour if it appears in all
    for nm in sorted(names):
        for layout in ("reading", "row", "col"):
            for col_mode in ("counted", "const"):
                ok, const = True, None
                for a, o, f in zip(ins, outs, fs):
                    k, c = f[nm]
                    fill = [v for v in o.ravel().tolist() if v != 0]
                    if len(fill) != k or (k and len(set(fill)) != 1):
                        ok = False; break
                    if k == 0:
                        continue
                    col = fill[0]
                    if col_mode == "counted" and col != c:
                        ok = False; break
                    if col_mode == "const":
                        if const is None:
                            const = col
                        elif const != col:
                            ok = False; break
                    exp = _render(k, col, o.shape if layout == "reading" else None, layout)
                    if exp is None or exp.shape != o.shape or not (exp == o).all():
                        ok = False; break
                if ok:
                    def pred(q, nm=nm, layout=layout, col_mode=col_mode, const=const):
                        f = count_features(A(q))
                        if nm not in f:
                            return None
                        k, c = f[nm]
                        out = _render(k, c if col_mode == "counted" else const, fixed_shape if layout == "reading" else None, layout)
                        return None if out is None else T(out)
                    return pred
    return None


def _render(k, col, shape, layout):
    if layout == "reading":
        if shape is None or k > shape[0] * shape[1]:
            return None
        out = np.zeros(shape, int).ravel(); out[:k] = col
        return out.reshape(shape)
    if k == 0:
        return None
    return np.full((1, k) if layout == "row" else (k, 1), col)


def primitives():
    """name -> fn. Expanded parametric families."""
    P = {}
    for s in ("largest", "smallest", "top", "bottom", "left", "right", "unique_color", "rare_color"):
        P[f"crop_obj_{s}"] = crop_obj(s)
        P[f"crop_objm_{s}"] = crop_obj(s, by_color=False)
    P["crop_all"] = crop_all
    for k in (2, 3):
        P[f"down{k}"] = downscale(k); P[f"up{k}"] = upscale(k)
    for r, c in ((1, 2), (2, 1), (2, 2), (3, 3), (1, 3), (3, 1)):
        P[f"tile{r}x{c}"] = tile(r, c)
        P[f"mtile{r}x{c}"] = tile(r, c, "mirror")
    P["self_tile"] = self_tile
    for d in ("down", "up", "left", "right"):
        P[f"gravity_{d}"] = gravity(d)
    for ax, nm in ((0, "tb"), (1, "lr")):
        for op in ("and", "or", "xor", "nor", "left_only", "right_only"):
            P[f"halves_{nm}_{op}"] = halves(ax, op)
        P[f"overlay_{nm}"] = overlay_halves(ax)
    for k in ("lr", "ud", "both", "diag"):
        P[f"symm_{k}"] = symmetrize(k)
        P[f"repair_{k}"] = repair_symm(k)
    P["keep_largest"] = keep_largest
    for k in (1, 2):
        P[f"remove_small{k}"] = remove_small(k)
    P["fill_holes"] = fill_holes
    P["majority_color"] = majority_color
    P["count_objects_row"] = count_objects_row
    for d in ("h", "v", "hv", "down", "right", "diag"):
        P[f"lines_{d}"] = draw_lines(d)
    P["sort_rows_by_count"] = sort_rows_by_count
    return P


def as_ops(cost=0.03, costs=None):
    """Primitives in icl.compose's op format: name -> ('grid', fn, cost)."""
    costs = costs or {}
    return {"grid:" + n: ("grid", f, costs.get("grid:" + n, cost)) for n, f in primitives().items()}


# ---------------------------------------------------------------- round 3: grid ops mined from numpy
def _np_candidates():
    """Array operations from numpy with small parameters (the grid analogue of the stdlib mining): shifts,
    repeats, sorts along an axis, running max/min in each direction (ray fills), triangles, pads and crops,
    row/column deduplication, strided sampling, logical reductions. Kept if they apply and behave differently."""
    C = {}
    for ax in (0, 1):
        for k in (1, -1, 2, -2):
            C[f"np.roll({k},ax{ax})"] = (lambda k, ax: lambda a: np.roll(a, k, axis=ax))(k, ax)
        for k in (2, 3):
            C[f"np.repeat({k},ax{ax})"] = (lambda k, ax: lambda a: np.repeat(a, k, axis=ax))(k, ax)
        C[f"np.sort(ax{ax})"] = (lambda ax: lambda a: np.sort(a, axis=ax))(ax)
        C[f"np.sort(ax{ax})[::-1]"] = (lambda ax: lambda a: np.flip(np.sort(a, axis=ax), axis=ax))(ax)
        for fl in (False, True):
            C[f"np.maximum.accumulate(ax{ax},{'rev' if fl else 'fwd'})"] = (lambda ax, fl: lambda a: (np.flip(np.maximum.accumulate(np.flip(a, ax), axis=ax), ax) if fl else np.maximum.accumulate(a, axis=ax)))(ax, fl)
        C[f"np.unique(ax{ax})"] = (lambda ax: lambda a: _dedupe_lines(a, ax))(ax)
        C[f"np.any(ax{ax})"] = (lambda ax: lambda a: (a != 0).any(axis=ax).astype(int)[None] if ax == 0 else (a != 0).any(axis=1).astype(int)[:, None])(ax)
        C[f"stride2(ax{ax})"] = (lambda ax: lambda a: a[::2] if ax == 0 else a[:, ::2])(ax)
    C["np.triu"] = np.triu; C["np.tril"] = np.tril
    C["np.fliplr(np.triu)"] = lambda a: np.fliplr(np.triu(np.fliplr(a)))
    C["np.pad(1)"] = lambda a: np.pad(a, 1)
    C["crop_border"] = lambda a: a[1:-1, 1:-1] if min(a.shape) > 2 else None
    C["fg_to_majority"] = lambda a: (lambda v: np.where(a != 0, v, 0))(np.bincount(a[a != 0]).argmax() if (a != 0).any() else 0)
    C["np.diag_mask"] = lambda a: np.where(np.eye(*a.shape, dtype=bool) | np.fliplr(np.eye(*a.shape, dtype=bool)), a, 0)
    C["np.kron(a!=0, a)"] = lambda a: np.kron((a != 0).astype(int), a) if a.size <= 25 else None
    C["np.kron(a, ones2)_outline"] = lambda a: np.kron(a, np.array([[1, 1], [1, 0]]))
    return C


def _dedupe_lines(a, ax):
    if ax == 0:
        keep = [i for i in range(a.shape[0]) if i == 0 or not np.array_equal(a[i], a[i - 1])]
        return a[keep]
    keep = [j for j in range(a.shape[1]) if j == 0 or not np.array_equal(a[:, j], a[:, j - 1])]
    return a[:, keep]


_PROBES = None


def numpy_ops(cost=0.035):
    """name -> ('grid', fn, cost); one op per distinct behaviour on probe grids, none equal to a primitive."""
    global _PROBES
    rng = np.random.default_rng(0)
    if _PROBES is None:
        _PROBES = []
        for h, w in ((3, 3), (4, 5), (5, 4), (6, 6)):
            a = np.zeros((h, w), int)
            m = rng.random((h, w)) < 0.35
            a[m] = rng.integers(1, 5, m.sum())
            _PROBES.append(a)
    seen = set()
    for f in primitives().values():
        try:
            seen.add(tuple(f(T(p)) for p in _PROBES))
        except Exception:
            pass
    out = {}
    for n, fn in _np_candidates().items():
        def g(grid, fn=fn):
            try:
                r = fn(A(grid))
            except Exception:
                return None
            return None if r is None else T(r)
        sig = tuple(g(T(p)) for p in _PROBES)
        if all(x is None for x in sig) or sig in seen or all(x == T(p) for x, p in zip(sig, _PROBES)):
            continue
        seen.add(sig)
        out["gnp:" + n] = ("grid", g, cost)
    return out


# ---------------------------------------------------------------- round 4: grid ops mined from scipy.ndimage
def _ndi_candidates():
    """scipy.ndimage morphology, filters and labelling applied to the grid or its foreground mask, with the
    result coloured back (mask ops: new cells take the majority foreground colour, kept cells keep theirs)."""
    C = {}
    try:
        from scipy import ndimage as ndi
    except ImportError:
        return C
    st4 = ndi.generate_binary_structure(2, 1); st8 = ndi.generate_binary_structure(2, 2)

    def colour(a, m):
        fg = a[a != 0]
        maj = np.bincount(fg).argmax() if fg.size else 1
        return np.where(m, np.where(a != 0, a, maj), 0)
    for sn, st in (("4", st4), ("8", st8)):
        for op in ("binary_dilation", "binary_erosion", "binary_opening", "binary_closing"):
            C[f"{op}{sn}"] = (lambda f, st: lambda a: colour(a, f(a != 0, structure=st)))(getattr(ndi, op), st)
        C[f"outline{sn}"] = (lambda st: lambda a: colour(a, (a != 0) & ~ndi.binary_erosion(a != 0, structure=st)))(st)
        C[f"halo{sn}"] = (lambda st: lambda a: np.where((a == 0) & ndi.binary_dilation(a != 0, structure=st), 10, a))(st)
        C[f"label_keep_largest{sn}"] = (lambda st: lambda a: _keep_label(a, st, "largest"))(st)
        C[f"label_keep_smallest{sn}"] = (lambda st: lambda a: _keep_label(a, st, "smallest"))(st)
        C[f"label_drop_largest{sn}"] = (lambda st: lambda a: _keep_label(a, st, "drop_largest"))(st)
        C[f"label_size_color{sn}"] = (lambda st: lambda a: _label_size(a, st))(st)
    C["binary_fill_holes"] = lambda a: colour(a, ndi.binary_fill_holes(a != 0))
    C["holes_only"] = lambda a: np.where(ndi.binary_fill_holes(a != 0) & (a == 0), 10, a)
    for k in (3,):
        C[f"median_filter{k}"] = (lambda k: lambda a: ndi.median_filter(a, size=k, mode="constant"))(k)
        C[f"maximum_filter{k}"] = (lambda k: lambda a: ndi.maximum_filter(a, size=k, mode="constant"))(k)
        C[f"minimum_filter{k}"] = (lambda k: lambda a: ndi.minimum_filter(a, size=k, mode="constant"))(k)
    C["mode_filter3"] = lambda a: ndi.generic_filter(a, lambda v: np.bincount(v.astype(int)).argmax(), size=3, mode="constant")
    C["distance_to_fg"] = lambda a: np.minimum(ndi.distance_transform_cdt(a == 0), 9).astype(int)
    C["center_of_mass_dot"] = lambda a: (lambda c: (lambda z: (z.__setitem__(c, a[a != 0].max()), z)[1])(np.zeros_like(a)))(tuple(int(round(v)) for v in ndi.center_of_mass(a != 0))) if (a != 0).any() else None
    return C


def _keep_label(a, st, mode):
    from scipy import ndimage as ndi
    lab, n = ndi.label(a != 0, structure=st)
    if n < 2:
        return None
    sizes = np.bincount(lab.ravel())[1:]
    if mode == "largest":
        keep = lab == (np.argmax(sizes) + 1)
    elif mode == "smallest":
        keep = lab == (np.argmin(sizes) + 1)
    else:
        keep = (lab != (np.argmax(sizes) + 1)) & (lab != 0)
    return np.where(keep, a, 0)


def _label_size(a, st):
    """Each object recoloured by its size (1-9): a mask a fitted colour map can turn into any size -> colour rule."""
    from scipy import ndimage as ndi
    lab, n = ndi.label(a != 0, structure=st)
    if n == 0:
        return None
    sizes = np.bincount(lab.ravel())
    return np.where(lab > 0, np.minimum(sizes[lab], 9), 0)


def ndimage_ops(cost=0.035):
    """name -> ('grid', fn, cost): scipy.ndimage candidates kept once per behaviour, distinct from the other pools."""
    numpy_ops()  # fills the probes
    seen = set()
    for f in list(primitives().values()):
        try:
            seen.add(tuple(f(T(p)) for p in _PROBES))
        except Exception:
            pass
    for k, (_, f, _) in numpy_ops().items():
        seen.add(tuple(f(T(p)) for p in _PROBES))
    out = {}
    for n, fn in _ndi_candidates().items():
        def g(grid, fn=fn):
            try:
                r = fn(A(grid))
            except Exception:
                return None
            if r is None:
                return None
            r = np.asarray(r).astype(int)
            if (r == 10).any():  # a fresh colour: the smallest colour not in the grid
                free = [c for c in range(1, 10) if c not in A(grid)]
                if not free:
                    return None
                r = np.where(r == 10, free[-1], r)
            return T(r)
        sig = tuple(g(T(p)) for p in _PROBES)
        if all(x is None for x in sig) or sig in seen or all(x == T(p) for x, p in zip(sig, _PROBES)):
            continue
        seen.add(sig)
        out["ndi:" + n] = ("grid", g, cost)
    return out


# ---------------------------------------------------------------- round 6: the ARC agent's transform library
def arc_ops(cost=0.035):
    """The 292 grid transforms of penlogic/arc/arcsolve at tag arc-freeze-4 (extracted read-only into
    data/vendor/arcsolve by `git archive`), as compose operations, minus those that behave like one already in
    the pools on the probe grids."""
    import sys, os
    vend = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "vendor")
    uni = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
    if os.path.isdir(os.path.join(uni, "arcsolve")) and os.path.isdir(os.path.join(uni, "parts")):
        vend = uni      # unified tree: the live ARC part (arcsolve/ at the repo root), not a vendored export
    if not os.path.isdir(os.path.join(vend, "arcsolve")):
        return {}
    if vend not in sys.path:
        sys.path.insert(0, vend)
    try:
        from arcsolve import transforms as AT
    except Exception:
        return {}
    numpy_ops()
    seen = set()
    for f in list(primitives().values()):
        try:
            seen.add(tuple(f(T(p)) for p in _PROBES))
        except Exception:
            pass
    from .compose import base_ops
    base_grid = {k: v for k, v in base_ops().items() if v[0] == "grid"}
    for pool in (numpy_ops(), ndimage_ops(), base_grid):
        for k, (_, f, _) in pool.items():
            try:
                seen.add(tuple(f(T(p)) for p in _PROBES))
            except Exception:
                pass
    out = {}
    for n, fn in AT.TRANSFORMS:
        def g(grid, fn=fn):
            try:
                r = fn(tuple(tuple(int(v) for v in row) for row in grid))
            except Exception:
                return None
            if r is None:
                return None
            a = A(r)
            if a.ndim != 2 or a.size == 0 or a.max() > 9 or a.min() < 0:
                return None
            return T(a)
        sig = tuple(g(T(p)) for p in _PROBES)
        if all(x is None for x in sig) or sig in seen:
            continue
        seen.add(sig)
        out["arc:" + n] = ("grid", g, cost)
    return out
