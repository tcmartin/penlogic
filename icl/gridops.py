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
