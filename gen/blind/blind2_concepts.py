"""Second blind set of ARC-style task generators (written without looking at the solver).

Every generator is registered with @blind(family) and named with the prefix c_.
Rule descriptions live in the docstrings.
"""
from gen.blind_api import (blind, blank, copy, size_for, colors, rand_shape, shape_hw, place_objects,
                           components, components_multi, add_noise, rot90, fliplr, flipud, transpose)


# ----------------------------------------------------------------------------------------------- helpers

def _rotk(g, k):
    for _ in range(k % 4):
        g = rot90(g)
    return g


def _tpair(kind):
    """(T, Tinv) for a grid transform id 0-7 (0-3 rotations, 4 fliplr, 5 flipud, 6 transpose)."""
    if kind < 4:
        return (lambda g: _rotk(g, kind)), (lambda g: _rotk(g, 4 - kind))
    f = {4: fliplr, 5: flipud, 6: transpose}[kind]
    return f, f


def _oriented(T, Tinv, rule):
    def r(g):
        out = rule(Tinv(g))
        return None if out is None else T(out)
    return r


def _bbox(pts):
    ys = [p[0] for p in pts]
    xs = [p[1] for p in pts]
    return min(ys), min(xs), max(ys), max(xs)


def _crop(g, y0, x0, y1, x1):
    return [r[x0:x1 + 1] for r in g[y0:y1 + 1]]


def _blob(rng, n, maxh, maxw):
    """Exactly n 4-connected cells inside a maxh x maxw box, normalised to (0, 0); None if impossible."""
    if n > maxh * maxw:
        return None
    pts = {(rng.randrange(maxh), rng.randrange(maxw))}
    tries = 0
    while len(pts) < n and tries < 400:
        tries += 1
        y, x = rng.choice(sorted(pts))
        dy, dx = rng.choice([(0, 1), (1, 0), (0, -1), (-1, 0)])
        if 0 <= y + dy < maxh and 0 <= x + dx < maxw:
            pts.add((y + dy, x + dx))
    if len(pts) < n:
        return None
    y0 = min(y for y, x in pts)
    x0 = min(x for y, x in pts)
    return {(y - y0, x - x0) for y, x in pts}


def _place_rects(rng, H, W, items, tries=60):
    """Place (h, w, colour_fn) boxes without touching (1-cell gap). Returns the grid or None. Fast for boxes."""
    g = blank(H, W)
    boxes = []
    for h, w, fn in items:
        if h > H or w > W:
            return None
        for _ in range(tries):
            oy, ox = rng.randint(0, H - h), rng.randint(0, W - w)
            if all(oy > b[2] + 1 or oy + h - 1 < b[0] - 1 or ox > b[3] + 1 or ox + w - 1 < b[1] - 1 for b in boxes):
                boxes.append((oy, ox, oy + h - 1, ox + w - 1))
                for y in range(h):
                    for x in range(w):
                        v = fn(y, x)
                        if v:
                            g[oy + y][ox + x] = v
                break
        else:
            return None
    return g


def _full_rows(g, c):
    return [y for y, r in enumerate(g) if all(v == c for v in r)]


def _full_cols(g, c):
    return [x for x in range(len(g[0])) if all(r[x] == c for r in g)]


def _segments(n, seps):
    out, start = [], 0
    for s in sorted(seps) + [n]:
        if s > start:
            out.append((start, s - 1))
        start = s + 1
    return out


def _split_panels(g, D):
    """Panels (reading order) of a grid divided by full lines of colour D; None if there are no dividers."""
    rs, cs = _full_rows(g, D), _full_cols(g, D)
    if not rs and not cs:
        return None
    panels = []
    for y0, y1 in _segments(len(g), rs):
        for x0, x1 in _segments(len(g[0]), cs):
            panels.append(_crop(g, y0, x0, y1, x1))
    return panels


def _build_panels(panels, R, C, D):
    ph, pw = len(panels[0]), len(panels[0][0])
    H, W = R * ph + R - 1, C * pw + C - 1
    g = blank(H, W, D)
    for i, p in enumerate(panels):
        oy, ox = (i // C) * (ph + 1), (i % C) * (pw + 1)
        for y in range(ph):
            for x in range(pw):
                g[oy + y][ox + x] = p[y][x]
    return g


def _layout(rng, level, n_min=3):
    opts = {0: [(1, 3), (3, 1)], 1: [(1, 3), (3, 1), (1, 4)], 2: [(1, 4), (2, 2), (4, 1), (1, 3)],
            3: [(2, 2), (2, 3), (3, 2), (1, 5)]}[level]
    opts = [o for o in opts if o[0] * o[1] >= n_min]
    return rng.choice(opts)


def _rand_panel(rng, ph, pw, cols, dens=0.5):
    return [[rng.choice(cols) if rng.random() < dens else 0 for _ in range(pw)] for _ in range(ph)]


def _scale(p, k):
    return [[v for v in r for _ in range(k)] for r in p for _ in range(k)]


# ------------------------------------------------------------------------------------- sequence-extend

@blind("sequence-extend")
def c_bar_sequence_extend(rng, level):
    """Bars standing on one edge, evenly spaced, whose lengths form an arithmetic sequence (growing or
    shrinking). The output continues the sequence (same spacing, same step, same colour cycle) across the
    rest of the grid."""
    two = level >= 1 and rng.random() < 0.5
    cs = colors(rng, 2)
    kind = 0 if level == 0 else rng.randrange(4)
    T, Tinv = _tpair(kind)

    def sampler(r):
        gap = 1 if level < 2 else r.choice([1, 1, 2])
        p = gap + 1
        d = r.choice([1] if level == 0 else [1, 2])
        n = r.randint(4, 6 + level)
        if level >= 2 and r.random() < 0.4:
            d = -d
        if d > 0:
            s = r.randint(1, 2)
        else:
            s = 1 + (n - 1) * (-d) + r.randint(0, 1)
        x0 = r.randint(0, 1)
        W = x0 + (n - 1) * p + 1 + r.randint(0, p - 1)
        H = max(s, s + (n - 1) * d) + r.randint(0, 2)
        if H > 30 or W > 30 or H < 3:
            return None
        m = r.randint(3 if level < 2 else 2, n - 1)
        g = blank(H, W)
        for i in range(m):
            h = s + i * d
            c = cs[i % 2] if two else cs[0]
            for y in range(H - h, H):
                g[y][x0 + i * p] = c
        return T(g)

    def rule(g):
        H, W = len(g), len(g[0])
        cols = [x for x in range(W) if any(g[y][x] for y in range(H))]
        if len(cols) < 2:
            return None
        x0, p = cols[0], cols[1] - cols[0]
        if any(cols[i] != x0 + i * p for i in range(len(cols))):
            return None
        hs, cl = [], []
        for x in cols:
            col = [g[y][x] for y in range(H)]
            h = sum(1 for v in col if v)
            if any(col[y] == 0 for y in range(H - h, H)):
                return None
            hs.append(h)
            cl.append(col[H - 1])
        d = hs[1] - hs[0]
        if d == 0 or any(hs[i] != hs[0] + i * d for i in range(len(hs))):
            return None
        per = 1 if len(set(cl)) == 1 else 2
        if per == 2 and any(cl[i] != cl[i % 2] for i in range(len(cl))):
            return None
        out = copy(g)
        i = len(cols)
        while x0 + i * p < W:
            h = hs[0] + i * d
            if h <= 0 or h > H:
                return None
            for y in range(H - h, H):
                out[y][x0 + i * p] = cl[i % per]
            i += 1
        return out

    return sampler, _oriented(T, Tinv, rule), {}


@blind("sequence-extend")
def c_concentric_from_row(rng, level):
    """The input is a single row (or column) of colours. The output is a square of concentric rings, one
    ring per input cell, ordered from the outside in (or inside out; fixed for the task)."""
    rev = level >= 1 and rng.random() < 0.5
    vertical = level >= 2 and rng.random() < 0.5

    def sampler(r):
        k = r.randint(2, min(5, 3 + level))
        seq = colors(r, k)
        return [[c] for c in seq] if vertical else [seq]

    def rule(g):
        seq = [v for row in g for v in row]
        if rev:
            seq = seq[::-1]
        k = len(seq)
        N = 2 * k - 1
        return [[seq[min(y, x, N - 1 - y, N - 1 - x)] for x in range(N)] for y in range(N)]

    return sampler, rule, {}


@blind("sequence-extend")
def c_cyclic_shift_rows(rng, level):
    """The input is one row (or column). The output is a square whose i-th row is the input shifted
    cyclically by i cells in a fixed direction."""
    dirn = rng.choice([1, -1])
    tr = level >= 2 and rng.random() < 0.5
    pal = colors(rng, 4)

    def sampler(r):
        k = r.randint(3, min(8, 4 + level))
        use = pal[:r.randint(2, 4)] + ([0] if level >= 1 else [])
        row = [r.choice(use) for _ in range(k)]
        if len(set(row)) == 1:
            return None
        return [[v] for v in row] if tr else [row]

    def rule(g):
        row = [v for rr in g for v in rr]
        k = len(row)
        out = [[row[(j - dirn * i) % k] for j in range(k)] for i in range(k)]
        return transpose(out) if tr else out

    return sampler, rule, {}


# ---------------------------------------------------------------------------------------- count-layout

@blind("count-layout")
def c_count_to_3x3(rng, level):
    """Count the objects of one colour (other-coloured objects are distractors at higher levels). The output
    is a 3x3 grid with that many cells filled with the colour in reading order (column order at level 3
    for some tasks)."""
    c = colors(rng, 1)[0]
    colmajor = level >= 3 and rng.random() < 0.5

    def sampler(r):
        n = r.randint(1, 5 if level == 0 else 9)
        shapes = [(rand_shape(r, 2, 2 + (level >= 2)), c) for _ in range(n)]
        if level >= 1:
            d = r.choice([x for x in range(1, 10) if x != c])
            shapes += [(rand_shape(r, 2, 3), d) for _ in range(r.randint(1, 2 + level))]
        r.shuffle(shapes)
        H, W = r.randint(8, 11 + 2 * level), r.randint(8, 11 + 2 * level)
        res = place_objects(r, H, W, shapes)
        return res and res[0]

    def rule(g):
        n = sum(1 for col, pts in components(g, diag=True) if col == c)
        if n == 0 or n > 9:
            return None
        out = blank(3, 3)
        for i in range(n):
            y, x = (i % 3, i // 3) if colmajor else (i // 3, i % 3)
            out[y][x] = c
        return out

    return sampler, rule, {}


@blind("count-layout")
def c_distinct_colors_row(rng, level):
    """List the colours present in the grid, ordered by where each colour first appears from the left (or
    from the top, giving a column, for some tasks)."""
    axis = 1 if level < 2 else rng.choice([0, 1])

    def sampler(r):
        k = r.randint(2, min(6, 3 + level))
        cs = colors(r, k)
        shapes = []
        for c in cs:
            for _ in range(r.randint(1, 1 + (level >= 1))):
                shapes.append((rand_shape(r, 3, 3), c))
        r.shuffle(shapes)
        H, W = r.randint(7, 10 + 3 * level), r.randint(7, 10 + 3 * level)
        res = place_objects(r, H, W, shapes)
        return res and res[0]

    def rule(g):
        first = {}
        for y, row in enumerate(g):
            for x, v in enumerate(row):
                if v:
                    key = x if axis == 1 else y
                    first[v] = min(first.get(v, 99), key)
        if len(set(first.values())) != len(first) or len(first) < 2:
            return None
        order = sorted(first, key=lambda c: first[c])
        return [order] if axis == 1 else [[c] for c in order]

    return sampler, rule, {}


@blind("count-layout")
def c_object_count_square(rng, level):
    """The output is an N x N square filled with the objects' colour, where N is the number of objects."""

    def sampler(r):
        n = r.randint(1, 4 + (level >= 2))
        c = colors(r, 1)[0]
        shapes = [(rand_shape(r, 2 + (level >= 1), 3), c) for _ in range(n)]
        H, W = r.randint(6, 9 + 3 * level), r.randint(6, 9 + 3 * level)
        res = place_objects(r, H, W, shapes)
        return res and res[0]

    def rule(g):
        comps = components(g, diag=True)
        cs = {c for c, pts in comps}
        if len(cs) != 1 or not comps:
            return None
        n = len(comps)
        return blank(n, n, cs.pop())

    return sampler, rule, {}


@blind("count-layout")
def c_sort_by_size_row(rng, level):
    """Objects of different sizes and colours. The output lists their colours in a single row (or column)
    ordered from the largest object to the smallest (or the reverse; fixed for the task)."""
    desc = True if level == 0 else rng.random() < 0.5
    col_out = level >= 2 and rng.random() < 0.5

    def sampler(r):
        k = r.randint(3, min(5, 3 + level))
        sizes = r.sample(range(1, 8 + level), k)
        cs = colors(r, k)
        shapes = []
        for n, c in zip(sizes, cs):
            s = _blob(r, n, 3, 4)
            if s is None:
                return None
            shapes.append((s, c))
        H, W = r.randint(8, 11 + 3 * level), r.randint(8, 11 + 3 * level)
        res = place_objects(r, H, W, shapes)
        return res and res[0]

    def rule(g):
        comps = components(g, diag=True)
        cs = [c for c, p in comps]
        if len(set(cs)) != len(cs) or len(cs) < 2:
            return None
        sizes = [len(p) for c, p in comps]
        if len(set(sizes)) != len(sizes):
            return None
        order = [c for c, p in sorted(comps, key=lambda t: len(t[1]), reverse=desc)]
        return [[c] for c in order] if col_out else [order]

    return sampler, rule, {}


# ------------------------------------------------------------------------------------------- frame-fit

@blind("frame-fit")
def c_scale_into_frame(rng, level):
    """A small solid multicolour pattern and an empty rectangular frame whose inside is an exact multiple of
    the pattern size. The output is the frame with the pattern enlarged to fill its inside."""
    F = colors(rng, 1)[0]
    pool = [c for c in range(1, 10) if c != F]

    def sampler(r):
        a, b = (2, 2) if level == 0 else (r.randint(2, 3), r.randint(2, 3))
        k = 2 if level == 0 else r.choice([2, 3])
        P = [[r.choice(pool[:3 + level]) for _ in range(b)] for _ in range(a)]
        if len({v for row in P for v in row}) < 2:
            return None
        ih, iw = k * a, k * b
        fcol = lambda y, x: F if y in (0, ih + 1) or x in (0, iw + 1) else 0
        H = r.randint(ih + 2, min(30, ih + 6 + 2 * level))
        W = r.randint(max(iw + 2, 6), min(30, iw + b + 6 + 2 * level))
        items = [(ih + 2, iw + 2, fcol), (a, b, lambda y, x: P[y][x])]
        r.shuffle(items)
        return _place_rects(r, H, W, items)

    def rule(g):
        fc = [(y, x) for y, row in enumerate(g) for x, v in enumerate(row) if v == F]
        pc = [(y, x) for y, row in enumerate(g) for x, v in enumerate(row) if v not in (0, F)]
        if not fc or not pc:
            return None
        y0, x0, y1, x1 = _bbox(fc)
        ih, iw = y1 - y0 - 1, x1 - x0 - 1
        py0, px0, py1, px1 = _bbox(pc)
        pa, pb = py1 - py0 + 1, px1 - px0 + 1
        if ih <= 0 or iw <= 0 or ih % pa or iw % pb or ih // pa != iw // pb:
            return None
        k = ih // pa
        out = blank(ih + 2, iw + 2, F)
        for y in range(ih):
            for x in range(iw):
                out[y + 1][x + 1] = g[py0 + y // k][px0 + x // k]
        return out

    return sampler, rule, {}


@blind("frame-fit")
def c_shrink_into_frame(rng, level):
    """A large blocky multicolour pattern (every cell an equal square block) and a small empty frame. The
    output is the frame with the pattern shrunk to fit exactly inside it."""
    F = colors(rng, 1)[0]
    pool = [c for c in range(1, 10) if c != F]

    def sampler(r):
        a, b = (2, 2) if level == 0 else (r.randint(2, 3), r.randint(2, 3 + (level >= 2)))
        k = 2 if level == 0 else r.choice([2, 3])
        P = [[r.choice(pool[:3 + level]) for _ in range(b)] for _ in range(a)]
        if len({v for row in P for v in row}) < 2:
            return None
        BP = _scale(P, k)
        fcol = lambda y, x: F if y in (0, a + 1) or x in (0, b + 1) else 0
        H = r.randint(max(k * a, a + 2), min(30, k * a + a + 5))
        W = r.randint(max(k * b, b + 2) + 2, min(30, k * b + b + 7))
        items = [(a + 2, b + 2, fcol), (k * a, k * b, lambda y, x: BP[y][x])]
        r.shuffle(items)
        return _place_rects(r, H, W, items)

    def rule(g):
        fc = [(y, x) for y, row in enumerate(g) for x, v in enumerate(row) if v == F]
        pc = [(y, x) for y, row in enumerate(g) for x, v in enumerate(row) if v not in (0, F)]
        if not fc or not pc:
            return None
        y0, x0, y1, x1 = _bbox(fc)
        ih, iw = y1 - y0 - 1, x1 - x0 - 1
        py0, px0, py1, px1 = _bbox(pc)
        ph, pw = py1 - py0 + 1, px1 - px0 + 1
        if ih <= 0 or iw <= 0 or ph % ih or pw % iw or ph // ih != pw // iw or ph // ih < 2:
            return None
        k = ph // ih
        out = blank(ih + 2, iw + 2, F)
        for y in range(ih):
            for x in range(iw):
                out[y + 1][x + 1] = g[py0 + y * k][px0 + x * k]
        return out

    return sampler, rule, {}


# --------------------------------------------------------------------------------------------- reflect

@blind("reflect")
def c_reflect_across_line(rng, level):
    """A straight full-length line crosses the grid. Every object is copied as its mirror image on the
    other side of the line (originals stay)."""
    L = colors(rng, 1)[0]
    pool = [c for c in range(1, 10) if c != L]
    kind = 0 if level == 0 else rng.randrange(4)
    both = level >= 2 and rng.random() < 0.5
    T, _ = _tpair(kind)

    def sampler(r):
        W = r.randint(7, min(29, 11 + 4 * level))
        H = r.randint(5, min(29, 9 + 3 * level))
        m = r.randint(W // 2 - 1, W // 2 + (level >= 2))
        xl = max(0, 2 * m - (W - 1))
        lw = m - xl
        if lw < 2:
            return None
        g = blank(H, W)
        for y in range(H):
            g[y][m] = L
        n = r.randint(1, 2 + (level >= 1))
        res = place_objects(r, H, lw, [(rand_shape(r, 3, min(3, lw)), r.choice(pool[:4])) for _ in range(n)])
        if not res:
            return None
        for y in range(H):
            for x in range(lw):
                g[y][xl + x] = res[0][y][x]
        if both:
            xr, xr1 = m + 1, min(W - 1, 2 * m)
            rw = xr1 - xr + 1
            res = place_objects(r, H, rw, [(rand_shape(r, 3, min(3, rw)), r.choice(pool[:4]))
                                           for _ in range(r.randint(1, 2))])
            if not res:
                return None
            for y in range(H):
                for x in range(rw):
                    if res[0][y][x]:
                        if g[y][2 * m - (xr + x)]:
                            return None
                        g[y][xr + x] = res[0][y][x]
        return T(g)

    def rule(g):
        H, W = len(g), len(g[0])
        cols, rows = _full_cols(g, L), _full_rows(g, L)
        if len(cols) == 1 and not rows:
            tr = False
        elif len(rows) == 1 and not cols:
            tr = True
            g = transpose(g)
            H, W = W, H
        else:
            return None
        m = _full_cols(g, L)[0]
        out = copy(g)
        for y in range(H):
            for x in range(W):
                v = g[y][x]
                if v and x != m:
                    tx = 2 * m - x
                    if not 0 <= tx < W:
                        return None
                    if out[y][tx] not in (0, v):
                        return None
                    out[y][tx] = v
        return transpose(out) if tr else out

    return sampler, rule, {}


def _rot_cells(cells, k):
    """Rotate a dict {(y, x): colour} by k quarter turns clockwise, renormalised to (0, 0)."""
    for _ in range(k % 4):
        h = max(y for y, x in cells) + 1
        cells = {(x, h - 1 - y): c for (y, x), c in cells.items()}
    y0 = min(y for y, x in cells)
    x0 = min(x for y, x in cells)
    return {(y - y0, x - x0): c for (y, x), c in cells.items()}


@blind("reflect")
def c_reflect_at_marker(rng, level):
    """Each object has a single marker cell touching one side of it. The object is copied as a mirror image
    on the far side of the marker, using the marker's row/column as the mirror axis. Markers stay."""
    M = colors(rng, 1)[0]
    pool = [c for c in range(1, 10) if c != M]
    A = rng.choice(pool)

    def sampler(r):
        H, W = r.randint(8, min(30, 11 + 4 * level)), r.randint(8, min(30, 11 + 4 * level))
        n = r.randint(1, 1 + level)
        shapes = []
        for _ in range(n):
            s = rand_shape(r, 3, 3, minc=3)
            h, w = shape_hw(s)
            col = A if level == 0 else r.choice(pool)
            ry = r.choice(sorted(y for y, x in s if x == w - 1))
            cells = {p: col for p in s}
            cells[(ry, w)] = M
            for y, x in s:
                cells[(y, 2 * w - x)] = 0
            side = 0 if level == 0 else r.randrange(4)
            cells = _rot_cells(cells, side)
            shapes.append((set(cells), (lambda cc: (lambda y, x: cc[(y, x)]))(cells)))
        res = place_objects(r, H, W, shapes)
        return res and res[0]

    def rule(g):
        H, W = len(g), len(g[0])
        out = copy(g)
        comps = components_multi(g)
        if not comps:
            return None
        for _, pts in comps:
            mk = [p for p in pts if g[p[0]][p[1]] == M]
            ob = [p for p in pts if g[p[0]][p[1]] != M]
            if len(mk) != 1 or not ob:
                return None
            my, mx = mk[0]
            y0, x0, y1, x1 = _bbox(ob)
            outx, outy = not x0 <= mx <= x1, not y0 <= my <= y1
            if outx == outy:
                return None
            for y, x in ob:
                ty, tx = (y, 2 * mx - x) if outx else (2 * my - y, x)
                if not (0 <= ty < H and 0 <= tx < W) or g[ty][tx]:
                    return None
                out[ty][tx] = g[y][x]
        return out

    return sampler, rule, {}


# ------------------------------------------------------------------------------------------- odd-panel

@blind("odd-panel")
def c_panel_symmetric(rng, level):
    """The grid is split into panels by divider lines. Exactly one panel is mirror-symmetric (left-right,
    or top-bottom for some tasks); the output is that panel."""
    D = colors(rng, 1)[0]
    pool = [c for c in range(1, 10) if c != D]
    axis = 0 if level == 0 else rng.randrange(2)
    flip = fliplr if axis == 0 else flipud
    other = flipud if axis == 0 else fliplr

    def sampler(r):
        R, C = _layout(r, level)
        n = R * C
        ph, pw = r.randint(3, 4 + (level >= 2)), r.randint(3, 4 + (level >= 2))
        cols = r.sample(pool, r.randint(1, 2 + (level >= 2)))
        j = r.randrange(n)
        panels = []
        for i in range(n):
            p = _rand_panel(r, ph, pw, cols)
            if i == j:
                if axis == 0:
                    p = [row[:(pw + 1) // 2] + row[:pw // 2][::-1] for row in p]
                else:
                    p = p[:(ph + 1) // 2] + p[:ph // 2][::-1]
            panels.append(p)
        for i, p in enumerate(panels):
            if sum(1 for row in p for v in row if v) < 3:
                return None
            if (p == flip(p)) != (i == j) or p == other(p):
                return None
        return _build_panels(panels, R, C, D)

    def rule(g):
        ps = _split_panels(g, D)
        if not ps:
            return None
        hits = [p for p in ps if p == flip(p)]
        return hits[0] if len(hits) == 1 else None

    return sampler, rule, {}


@blind("odd-panel")
def c_panel_most_colors(rng, level):
    """The grid is split into panels by divider lines. Output the panel that uses the most different colours
    (or the fewest; fixed for the task)."""
    D = colors(rng, 1)[0]
    pool = [c for c in range(1, 10) if c != D]
    most = True if level == 0 else rng.random() < 0.5

    def sampler(r):
        R, C = _layout(r, level)
        n = R * C
        ph, pw = r.randint(3, 4 + (level >= 2)), r.randint(3, 4 + (level >= 2))
        counts = [r.randint(1, 4) for _ in range(n)]
        panels = []
        for k in counts:
            cs = r.sample(pool, k)
            cells = [(y, x) for y in range(ph) for x in range(pw)]
            r.shuffle(cells)
            m = r.randint(max(k, ph * pw // 3), max(k, 2 * ph * pw // 3))
            p = blank(ph, pw)
            for i, (y, x) in enumerate(cells[:m]):
                p[y][x] = cs[i] if i < k else r.choice(cs)
            panels.append(p)
        return _build_panels(panels, R, C, D)

    def rule(g):
        ps = _split_panels(g, D)
        if not ps or len(ps) < 3:
            return None
        nc = [len({v for row in p for v in row if v}) for p in ps]
        best = max(nc) if most else min(nc)
        if nc.count(best) != 1:
            return None
        return ps[nc.index(best)]

    return sampler, rule, {}


@blind("odd-panel")
def c_panel_odd_one(rng, level):
    """The grid is split into panels by divider lines. All panels are identical except one; the output is
    the one that differs."""
    D = colors(rng, 1)[0]
    pool = [c for c in range(1, 10) if c != D]

    def sampler(r):
        R, C = _layout(r, level)
        n = R * C
        ph, pw = r.randint(3, 4 + (level >= 2)), r.randint(3, 4 + (level >= 2))
        cols = r.sample(pool, r.randint(1, 3))
        base = _rand_panel(r, ph, pw, cols, 0.55)
        odd = copy(base)
        mode = r.randrange(2) if level >= 1 else 0
        if mode == 0:
            changes = r.randint(1, 2 + level)
            for _ in range(changes):
                y, x = r.randrange(ph), r.randrange(pw)
                odd[y][x] = r.choice([c for c in [0] + cols if c != odd[y][x]])
        else:
            new = r.choice([c for c in pool if c not in cols])
            old = r.choice(cols)
            odd = [[new if v == old else v for v in row] for row in odd]
        if odd == base:
            return None
        j = r.randrange(n)
        return _build_panels([odd if i == j else base for i in range(n)], R, C, D)

    def rule(g):
        ps = _split_panels(g, D)
        if not ps or len(ps) < 3:
            return None
        keys = [str(p) for p in ps]
        uniq = [p for p, k in zip(ps, keys) if keys.count(k) == 1]
        if len(uniq) != 1 or len(set(keys)) != 2:
            return None
        return uniq[0]

    return sampler, rule, {}


# -------------------------------------------------------------------------------------------- distance

@blind("distance")
def c_distance_rings(rng, level):
    """One seed cell (two at level 3). Every cell is coloured by its distance to the nearest seed (square
    rings, or diamonds for some tasks), cycling through a fixed colour sequence that starts with the seed's
    colour."""
    k = 2 if level < 2 else rng.choice([2, 3])
    pal = colors(rng, k)
    if rng.random() < 0.5:
        pal[1] = 0
    manh = level >= 2 and rng.random() < 0.5

    def sampler(r):
        H, W = r.randint(5, min(30, 8 + 3 * level)), r.randint(5, min(30, 8 + 3 * level))
        g = blank(H, W)
        ns = 1 if level < 3 else r.randint(1, 2)
        for _ in range(ns):
            g[r.randrange(H)][r.randrange(W)] = pal[0]
        return g

    def rule(g):
        H, W = len(g), len(g[0])
        seeds = [(y, x) for y in range(H) for x in range(W) if g[y][x]]
        if not seeds or any(g[y][x] != pal[0] for y, x in seeds):
            return None
        out = blank(H, W)
        for y in range(H):
            for x in range(W):
                d = min((abs(y - a) + abs(x - b)) if manh else max(abs(y - a), abs(x - b)) for a, b in seeds)
                out[y][x] = pal[d % k]
        return out

    return sampler, rule, {}


@blind("distance")
def c_rings_from_key(rng, level):
    """The top row holds a short colour key, separated from the field by a divider line. Around the seed
    cell in the field, draw rings at distance 1, 2, ... coloured by the key in order (square rings, or
    diamonds for some tasks). Rings are clipped by the field edges."""
    S, D = colors(rng, 2)
    pool = [c for c in range(1, 10) if c not in (S, D)]
    manh = level >= 2 and rng.random() < 0.5

    def sampler(r):
        k = r.randint(1, min(5, 2 + level))
        key = r.sample(pool, k)
        W = r.randint(max(k + 2, 6), min(30, 9 + 4 * level))
        Hf = r.randint(5, min(27, 8 + 4 * level))
        g = blank(Hf + 2, W)
        for i, c in enumerate(key):
            g[0][i] = c
        g[1] = [D] * W
        g[2 + r.randrange(Hf)][r.randrange(W)] = S
        return g

    def rule(g):
        rows = _full_rows(g, D)
        if len(rows) != 1:
            return None
        rd = rows[0]
        key = [v for row in g[:rd] for v in row if v]
        seeds = [(y, x) for y in range(rd + 1, len(g)) for x in range(len(g[0])) if g[y][x] == S]
        if not key or len(seeds) != 1:
            return None
        sy, sx = seeds[0]
        out = copy(g)
        for y in range(rd + 1, len(g)):
            for x in range(len(g[0])):
                d = abs(y - sy) + abs(x - sx) if manh else max(abs(y - sy), abs(x - sx))
                if 1 <= d <= len(key):
                    out[y][x] = key[d - 1]
        return out

    return sampler, rule, {}


@blind("distance")
def c_voronoi_seeds(rng, level):
    """A few single seed cells of different colours. Each cell takes the colour of the seed nearest to it
    (counting steps up/down/left/right); cells equally near two or more seeds stay empty."""

    def sampler(r):
        H, W = r.randint(5, min(30, 7 + 3 * level)), r.randint(5, min(30, 7 + 3 * level))
        n = r.randint(2, 2 + level)
        cs = colors(r, n)
        cells = r.sample([(y, x) for y in range(H) for x in range(W)], n)
        g = blank(H, W)
        for (y, x), c in zip(cells, cs):
            g[y][x] = c
        return g

    def rule(g):
        H, W = len(g), len(g[0])
        seeds = [(y, x, g[y][x]) for y in range(H) for x in range(W) if g[y][x]]
        if len(seeds) < 2 or len({c for _, _, c in seeds}) != len(seeds):
            return None
        out = blank(H, W)
        for y in range(H):
            for x in range(W):
                ds = sorted((abs(y - a) + abs(x - b), c) for a, b, c in seeds)
                if ds[0][0] != ds[1][0]:
                    out[y][x] = ds[0][1]
        return out

    return sampler, rule, {}


# ----------------------------------------------------------------------------------------- interleaved

@blind("interleaved")
def c_stripe_rects(rng, level):
    """Solid non-square rectangles of one colour get striped: every second line (starting with the second)
    along the rectangle's long side is recoloured. Wide rectangles get horizontal stripes, tall ones vertical
    stripes."""
    A, B = colors(rng, 2)

    def sampler(r):
        n = r.randint(1, 2 + level)
        shapes = []
        for _ in range(n):
            h, w = r.randint(2, 4 + level), r.randint(2, 4 + level)
            if h == w:
                w += 1
            shapes.append((h, w, lambda y, x: A))
        H, W = r.randint(8, min(30, 11 + 4 * level)), r.randint(8, min(30, 11 + 4 * level))
        return _place_rects(r, H, W, shapes)

    def rule(g):
        out = copy(g)
        comps = [p for c, p in components(g) if c == A]
        if not comps or any(c != A for c, p in components(g)):
            return None
        for pts in comps:
            y0, x0, y1, x1 = _bbox(pts)
            h, w = y1 - y0 + 1, x1 - x0 + 1
            if len(pts) != h * w or h == w:
                return None
            for y, x in pts:
                if (w > h and (y - y0) % 2 == 1) or (h > w and (x - x0) % 2 == 1):
                    out[y][x] = B
        return out

    return sampler, rule, {}


@blind("interleaved")
def c_alt_color_objects(rng, level):
    """Objects of one colour are recoloured alternately with two colours, taking the objects in order from
    left to right (or top to bottom for some tasks)."""
    A, B, C = colors(rng, 3)
    axis = 1 if level < 2 else rng.randrange(2)

    def sampler(r):
        n = r.randint(2, 3 + level)
        shapes = [(rand_shape(r, 3, 3), A) for _ in range(n)]
        H, W = r.randint(7, min(30, 10 + 4 * level)), r.randint(7, min(30, 10 + 4 * level))
        res = place_objects(r, H, W, shapes)
        return res and res[0]

    def rule(g):
        comps = components(g, diag=True)
        if len(comps) < 2 or any(c != A for c, p in comps):
            return None
        keys = [min(p[axis] for p in pts) for c, pts in comps]
        if len(set(keys)) != len(keys):
            return None
        out = copy(g)
        for i, (k, (c, pts)) in enumerate(sorted(zip(keys, comps))):
            for y, x in pts:
                out[y][x] = B if i % 2 == 0 else C
        return out

    return sampler, rule, {}


# ------------------------------------------------------------------------------------------- key-param

@blind("key-param")
def c_key_scale(rng, level):
    """Above a divider line, a key of N cells. Below it, a small shape. The output is the shape cropped and
    enlarged N times."""
    K, D = colors(rng, 2)
    pool = [c for c in range(1, 10) if c not in (K, D)]

    def sampler(r):
        k = r.randint(1, 3)
        s = _blob(r, r.randint(3, 7), 3, 3)
        if s is None:
            return None
        h, w = shape_hw(s)
        if h * k > 30 or w * k > 30:
            return None
        cs = [r.choice(pool)] if level == 0 else r.sample(pool, r.randint(1, 3))
        W = r.randint(max(6, w + 2), min(30, 8 + 3 * level))
        Hf = r.randint(max(4, h + 1), min(27, 7 + 3 * level))
        g = blank(Hf + 2, W)
        for i in range(k):
            g[0][i] = K
        g[1] = [D] * W
        oy, ox = r.randint(0, Hf - h), r.randint(0, W - w)
        for y, x in s:
            g[2 + oy + y][ox + x] = r.choice(cs)
        return g

    def rule(g):
        rows = _full_rows(g, D)
        if len(rows) != 1:
            return None
        rd = rows[0]
        k = sum(1 for row in g[:rd] for v in row if v == K)
        pts = [(y, x) for y in range(rd + 1, len(g)) for x in range(len(g[0])) if g[y][x]]
        if not pts or k == 0:
            return None
        return _scale(_crop(g, *_bbox(pts)), k)

    return sampler, rule, {}


@blind("key-param")
def c_key_row_order(rng, level):
    """A key strip lists colours in order, separated from the field by a divider line. The field has one bar
    per key slot, in shuffled order. The output moves each bar (keeping its length) to the slot whose key
    colour matches it."""
    D = colors(rng, 1)[0]
    pool = [c for c in range(1, 10) if c != D]
    kind = 0 if level < 2 else rng.choice([0, 4, 6])
    T, Tinv = _tpair(kind)

    def sampler(r):
        n = r.randint(2, min(6, 3 + level))
        gap = 0 if level < 2 else r.randint(0, 1)
        key = r.sample(pool, n)
        order = key[:]
        while order == key:
            r.shuffle(order)
        Wf = r.randint(4, min(27, 6 + 3 * level))
        H = n + (n - 1) * gap
        g = blank(H, Wf + 2)
        for y in range(H):
            g[y][1] = D
        for i in range(n):
            y = i * (gap + 1)
            g[y][0] = key[i]
            for x in range(r.randint(1, Wf)):
                g[y][2 + x] = order[i]
        return T(g)

    def rule(g):
        cols = _full_cols(g, D)
        if len(cols) != 1 or cols[0] != 1:
            return None
        slots = [y for y in range(len(g)) if g[y][0]]
        key = [g[y][0] for y in slots]
        lens = {}
        for y in range(len(g)):
            vals = [v for v in g[y][2:] if v]
            if vals:
                if len(set(vals)) != 1 or y not in slots:
                    return None
                lens[vals[0]] = len(vals)
        if sorted(lens) != sorted(key):
            return None
        out = copy(g)
        for y, c in zip(slots, key):
            out[y][2:] = [c] * lens[c] + [0] * (len(g[0]) - 2 - lens[c])
        return out

    return sampler, _oriented(T, Tinv, rule), {}


@blind("key-param")
def c_key_rotate(rng, level):
    """Above a divider line, a key of N cells (N = 0-3). Below it, one shape. The output is the shape
    cropped and turned N quarter turns clockwise."""
    K, D = colors(rng, 2)
    pool = [c for c in range(1, 10) if c not in (K, D)]

    def sampler(r):
        k = r.randint(0, 3)
        n = 3 if level < 2 else r.randint(3, 4)
        s = _blob(r, r.randint(n + 1, n * n - 2), n, n)
        if s is None or shape_hw(s) != (n, n):
            return None
        cs = [r.choice(pool)] if level == 0 else r.sample(pool, 2)
        m = blank(n, n)
        for y, x in s:
            m[y][x] = r.choice(cs)
        rots = [str(_rotk(m, i)) for i in range(4)]
        if len(set(rots)) != 4:
            return None
        W = r.randint(max(5, n + 2), min(30, 8 + 3 * level))
        Hf = r.randint(n + 1, min(27, 7 + 3 * level))
        g = blank(Hf + 2, W)
        for i in range(k):
            g[0][i] = K
        g[1] = [D] * W
        oy, ox = r.randint(0, Hf - n), r.randint(0, W - n)
        for y in range(n):
            for x in range(n):
                g[2 + oy + y][ox + x] = m[y][x]
        return g

    def rule(g):
        rows = _full_rows(g, D)
        if len(rows) != 1:
            return None
        rd = rows[0]
        k = sum(1 for row in g[:rd] for v in row if v == K)
        pts = [(y, x) for y in range(rd + 1, len(g)) for x in range(len(g[0])) if g[y][x]]
        if not pts:
            return None
        return _rotk(_crop(g, *_bbox(pts)), k)

    return sampler, rule, {}


# ---------------------------------------------------------------------------------------- gap-complete

@blind("gap-complete")
def c_line_gaps(rng, level):
    """Full-length straight lines have a few missing cells. The output fills the gaps, either with the
    line's own colour or with one fixed repair colour (fixed for the task)."""
    R = colors(rng, 1)[0]
    same = True if level == 0 else rng.random() < 0.5
    tr = level >= 1 and rng.random() < 0.5
    pool = [c for c in range(1, 10) if c != R]

    def sampler(r):
        H, W = r.randint(6, min(30, 9 + 4 * level)), r.randint(8, min(30, 10 + 4 * level))
        n = r.randint(1, min(H // 2, 2 + level))
        rows = sorted(r.sample(range(H), n))
        if any(b - a < 2 for a, b in zip(rows, rows[1:])):
            return None
        cs = r.sample(pool, n)
        g = blank(H, W)
        for y, c in zip(rows, cs):
            g[y] = [c] * W
            lo, hi = (1, W - 2) if level < 2 else (0, W - 1)
            for _ in range(r.randint(1, 2 + level)):
                g[y][r.randint(lo, hi)] = 0
        if level >= 3:
            free = [y for y in range(H) if all(abs(y - a) > 1 for a in rows)]
            for _ in range(r.randint(0, 3)):
                if free:
                    g[r.choice(free)][r.randrange(W)] = r.choice(pool)
        return transpose(g) if tr else g

    def rule(g):
        if tr:
            g = transpose(g)
        W = len(g[0])
        out = copy(g)
        found = False
        for y, row in enumerate(g):
            vals = [v for v in row if v]
            if len(vals) * 2 >= W and len(set(vals)) == 1:
                found = True
                out[y] = [v if v else (vals[0] if same else R) for v in row]
        if not found:
            return None
        return transpose(out) if tr else out

    return sampler, rule, {}


@blind("gap-complete")
def c_rect_outline_repair(rng, level):
    """Rectangle outlines (one colour each) have some cells missing along their sides (corners are intact).
    The output restores the missing cells with a fixed repair colour, or with the outline's own colour
    (fixed for the task)."""
    R = colors(rng, 1)[0]
    same = level >= 1 and rng.random() < 0.5
    pool = [c for c in range(1, 10) if c != R]

    def sampler(r):
        n = r.randint(1, 2 + level)
        cs = r.sample(pool, n)
        shapes = []
        for c in cs:
            h, w = r.randint(3, 5 + level), r.randint(3, 5 + level)
            ring = [(y, x) for y in range(h) for x in range(w) if y in (0, h - 1) or x in (0, w - 1)]
            side = [p for p in ring if p not in ((0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1))]
            gone = set(r.sample(side, min(len(side) - 1, r.randint(1, 2 + level))))
            shapes.append((h, w, (lambda ring_, gone_, c_: (lambda y, x: c_ if (y, x) in ring_ and (y, x) not in gone_
                                                             else 0))(set(ring), gone, c)))
        H, W = r.randint(8, min(30, 11 + 4 * level)), r.randint(8, min(30, 11 + 4 * level))
        return _place_rects(r, H, W, shapes)

    def rule(g):
        by = {}
        for y, row in enumerate(g):
            for x, v in enumerate(row):
                if v:
                    by.setdefault(v, []).append((y, x))
        if not by:
            return None
        out = copy(g)
        for c, pts in by.items():
            y0, x0, y1, x1 = _bbox(pts)
            if y1 - y0 < 2 or x1 - x0 < 2:
                return None
            for y in range(y0, y1 + 1):
                for x in range(x0, x1 + 1):
                    edge = y in (y0, y1) or x in (x0, x1)
                    if not edge and g[y][x]:
                        return None
                    if edge and g[y][x] == 0:
                        out[y][x] = c if same else R
        return out

    return sampler, rule, {}


# ---------------------------------------------------------------------------------------- align-orient

@blind("align-orient")
def c_align_to_ref(rng, level):
    """Objects sit in separate columns at different heights; one has the reference colour. Every other
    object moves up or down so that its top edge (or bottom edge; fixed for the task) lines up with the
    reference object's."""
    Rc = colors(rng, 1)[0]
    pool = [c for c in range(1, 10) if c != Rc]
    top = True if level == 0 else rng.random() < 0.5
    tr = level >= 2 and rng.random() < 0.5

    def sampler(r):
        n = r.randint(2, min(6, 3 + level))
        shapes = [rand_shape(r, 3 + (level >= 2), 3, minc=2) for _ in range(n)]
        cs = [Rc] + [r.choice(pool[:3 + level]) for _ in range(n - 1)]
        r.shuffle(cs)
        ws = [shape_hw(s)[1] for s in shapes]
        W = sum(ws) + n - 1 + r.randint(0, 2)
        mh = max(shape_hw(s)[0] for s in shapes)
        H = r.randint(mh + 3, min(30, mh + 6 + 2 * level))
        if W > 30:
            return None
        g = blank(H, W)
        x = r.randint(0, W - (sum(ws) + n - 1))
        tops = []
        for s, c in zip(shapes, cs):
            h, w = shape_hw(s)
            oy = r.randint(0, H - h)
            tops.append(oy if top else oy + h)
            for y, xx in s:
                g[oy + y][x + xx] = c
            x += w + 1
        if len(set(tops)) == 1:
            return None
        return transpose(g) if tr else g

    def rule(g):
        if tr:
            g = transpose(g)
        H = len(g)
        comps = components_multi(g)
        refs = [p for _, p in comps if any(g[y][x] == Rc for y, x in p)]
        if len(refs) != 1 or len(comps) < 2:
            return None
        ry0, _, ry1, _ = _bbox(refs[0])
        out = blank(H, len(g[0]))
        for _, pts in comps:
            y0, _, y1, _ = _bbox(pts)
            dy = (ry0 - y0) if top else (ry1 - y1)
            for y, x in pts:
                if not 0 <= y + dy < H:
                    return None
                out[y + dy][x] = g[y][x]
        return transpose(out) if tr else out

    return sampler, rule, {}


@blind("align-orient")
def c_align_marker_column(rng, level):
    """A full-length line and several objects, each containing one marker cell. Each object slides straight
    towards the line (perpendicular to it) until its marker cell lies on the line; the object is drawn over
    the line."""
    L, M = colors(rng, 2)
    pool = [c for c in range(1, 10) if c not in (L, M)]
    A = rng.choice(pool)
    kind = 0 if level < 2 else rng.choice([0, 6])
    T, Tinv = _tpair(kind)

    def sampler(r):
        n = r.randint(1, 2 + level)
        W = r.randint(9, min(30, 12 + 4 * level))
        m = r.randint(2, W - 3)
        objs = []
        for _ in range(n):
            s = _blob(r, r.randint(3, 6), 3, 4)
            if s is None:
                return None
            objs.append((s, r.choice(sorted(s)), A if level < 1 else r.choice(pool)))
        H = max(5, sum(shape_hw(s)[0] for s, _, _ in objs) + n - 1 + r.randint(0, 3))
        if H > 30:
            return None
        g = blank(H, W)
        for y in range(H):
            g[y][m] = L
        y = r.randint(0, H - (sum(shape_hw(s)[0] for s, _, _ in objs) + n - 1))
        for s, (my, mx), c in objs:
            h, w = shape_hw(s)
            opts = [ox for ox in range(0, W - w + 1) if ox + w - 1 < m - 1 or ox > m + 1]
            opts = [ox for ox in opts if 0 <= ox + (m - (ox + mx)) and ox + (m - (ox + mx)) + w <= W]
            if not opts:
                return None
            ox = r.choice(opts)
            for yy, xx in s:
                g[y + yy][ox + xx] = M if (yy, xx) == (my, mx) else c
            y += h + 1
        return T(g)

    def rule(g):
        H, W = len(g), len(g[0])
        cols = _full_cols(g, L)
        if len(cols) != 1:
            return None
        m = cols[0]
        base = copy(g)
        for y in range(H):
            base[y][m] = 0
        out = blank(H, W)
        for y in range(H):
            out[y][m] = L
        comps = components_multi(base)
        if not comps:
            return None
        for _, pts in comps:
            mk = [p for p in pts if g[p[0]][p[1]] == M]
            if len(mk) != 1:
                return None
            dx = m - mk[0][1]
            for y, x in pts:
                if not 0 <= x + dx < W:
                    return None
                out[y][x + dx] = g[y][x]
        return out

    return sampler, _oriented(T, Tinv, rule), {}


@blind("align-orient")
def c_rotate_to_ref(rng, level):
    """One shape has the reference colour; the others are turned copies of it in other colours. Each copy
    is turned in place (same bounding square) to match the reference's orientation, keeping its colour."""
    Rc = colors(rng, 1)[0]
    pool = [c for c in range(1, 10) if c != Rc]

    def sampler(r):
        n = 3 if level < 2 else r.randint(3, 4)
        s = _blob(r, r.randint(n + 1, n * n - 2), n, n)
        if s is None or shape_hw(s) != (n, n):
            return None
        m = [[1 if (y, x) in s else 0 for x in range(n)] for y in range(n)]
        if len({str(_rotk(m, i)) for i in range(4)}) != 4:
            return None
        k = r.randint(1, 1 + level)
        items = [(m, Rc)]
        cs = r.sample(pool, k) if level >= 1 else [r.choice(pool)] * k
        for c in cs:
            items.append((_rotk(m, r.randint(1, 3)), c))
        r.shuffle(items)
        shapes = [(n, n, (lambda mm, cc: (lambda y, x: cc if mm[y][x] else 0))(mm, c)) for mm, c in items]
        H, W = r.randint(8, min(30, 10 + 4 * level)), r.randint(8, min(30, 10 + 4 * level))
        return _place_rects(r, H, W, shapes)

    def rule(g):
        comps = components_multi(g)
        refs = [p for _, p in comps if g[p[0][0]][p[0][1]] == Rc]
        if len(refs) != 1:
            return None
        ref = _crop(g, *_bbox(refs[0]))
        mask = [[1 if v else 0 for v in row] for row in ref]
        rots = [str(_rotk(mask, i)) for i in range(4)]
        out = copy(g)
        for _, pts in comps:
            y0, x0, y1, x1 = _bbox(pts)
            c = g[pts[0][0]][pts[0][1]]
            if c == Rc:
                continue
            cur = [[1 if v else 0 for v in row] for row in _crop(g, y0, x0, y1, x1)]
            if str(cur) not in rots or len(cur) != len(mask) or len(cur[0]) != len(mask[0]):
                return None
            for y in range(len(mask)):
                for x in range(len(mask[0])):
                    out[y0 + y][x0 + x] = c if mask[y][x] else 0
        return out

    return sampler, rule, {}


# ------------------------------------------------------------------------------------------ multi-step

@blind("multi-step")
def c_recolor_by_inner_count(rng, level):
    """Rectangular containers of one colour hold 1, 2 or 3 dots. Each container's outline is recoloured
    according to how many dots it holds (a fixed colour per count; every count appears in every example)."""
    A, Dt = colors(rng, 2)
    counts = [1, 2] if level == 0 else [1, 2, 3]
    cmap = dict(zip(counts, colors(rng, len(counts), avoid=(0, A, Dt))))

    def sampler(r):
        n = r.randint(len(counts), len(counts) + level)
        ks = counts + [r.choice(counts) for _ in range(n - len(counts))]
        r.shuffle(ks)
        shapes = []
        for k in ks:
            h, w = r.randint(4, 5 + (level >= 2)), r.randint(4, 5 + (level >= 2))
            inner = [(y, x) for y in range(1, h - 1) for x in range(1, w - 1)]
            dots = set(r.sample(inner, k))
            shapes.append((h, w, (lambda h_, w_, d_: (lambda y, x: A if y in (0, h_ - 1) or x in (0, w_ - 1)
                                                      else (Dt if (y, x) in d_ else 0)))(h, w, dots)))
        H, W = r.randint(10, min(30, 13 + 4 * level)), r.randint(10, min(30, 13 + 4 * level))
        return _place_rects(r, H, W, shapes)

    def rule(g):
        out = copy(g)
        boxes = [p for c, p in components(g) if c == A]
        if not boxes:
            return None
        for pts in boxes:
            y0, x0, y1, x1 = _bbox(pts)
            k = sum(1 for y in range(y0, y1 + 1) for x in range(x0, x1 + 1) if g[y][x] == Dt)
            if k not in cmap:
                return None
            for y, x in pts:
                out[y][x] = cmap[k]
        return out

    return sampler, rule, {}


@blind("multi-step")
def c_shape_color_from_panel(rng, level):
    """A divider line splits the grid into two parts. One part holds a shape in a fixed neutral colour; the
    other holds a few cells of some colour. The output is the shape's part, with the shape painted in that
    other colour."""
    G, D = colors(rng, 2)
    pool = [c for c in range(1, 10) if c not in (G, D)]
    tr = level >= 2 and rng.random() < 0.5
    swap_ok = level >= 1

    def sampler(r):
        H = r.randint(4, min(14, 6 + 2 * level))
        wl, wr = r.randint(4, 6 + level), r.randint(3, 5 + level)
        s = rand_shape(r, min(H, 4 + level), min(wl, 4 + level), minc=4)
        h, w = shape_hw(s)
        if h > H or w > wl:
            return None
        left = blank(H, wl)
        oy, ox = r.randint(0, H - h), r.randint(0, wl - w)
        for y, x in s:
            left[oy + y][ox + x] = G
        X = r.choice(pool)
        right = blank(H, wr)
        cells = r.sample([(y, x) for y in range(H) for x in range(wr)], r.randint(1, 3 + level))
        for y, x in cells:
            right[y][x] = X
        parts = [left, right]
        if swap_ok and r.random() < 0.5:
            parts = parts[::-1]
        g = [a + [D] + b for a, b in zip(*parts)]
        return transpose(g) if tr else g

    def rule(g):
        if tr:
            g = transpose(g)
        cols = _full_cols(g, D)
        if len(cols) != 1:
            return None
        m = cols[0]
        a, b = [row[:m] for row in g], [row[m + 1:] for row in g]
        if any(G in row for row in b):
            a, b = b, a
        xs = {v for row in b for v in row if v}
        if len(xs) != 1 or not any(G in row for row in a):
            return None
        X = xs.pop()
        out = [[X if v == G else v for v in row] for row in a]
        return transpose(out) if tr else out

    return sampler, rule, {}
