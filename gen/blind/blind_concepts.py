"""Blind held-out ARC-style generators (written without looking at the solver).

Each generator's docstring states its rule. Families group related concepts.
"""
from gen.blind_api import (blind, blank, copy, size_for, colors, rand_shape, shape_hw, place_objects,
                           components, components_multi, add_noise, rot90, fliplr, flipud, transpose)

DIRS4 = [(0, 1), (1, 0), (0, -1), (-1, 0)]
DIRS8 = DIRS4 + [(1, 1), (1, -1), (-1, 1), (-1, -1)]


# ---------------------------------------------------------------- local helpers

def _norm(cells):
    y0 = min(y for y, x in cells)
    x0 = min(x for y, x in cells)
    return frozenset((y - y0, x - x0) for y, x in cells)


def _bbox(cells):
    ys = [y for y, x in cells]
    xs = [x for y, x in cells]
    return min(ys), min(xs), max(ys), max(xs)


def _is_rect(cells):
    s = _norm(cells)
    h, w = shape_hw(s)
    return len(s) == h * w


def _in(g, y, x):
    return 0 <= y < len(g) and 0 <= x < len(g[0])


def _find(g, c):
    return [(y, x) for y in range(len(g)) for x in range(len(g[0])) if g[y][x] == c]


def _rot_k(g, k):
    for _ in range(k % 4):
        g = rot90(g)
    return g


def _tf_cell(t, y, x, y0, x0, y1, x1):
    if t == 'lr':
        return y, x0 + x1 - x
    if t == 'ud':
        return y0 + y1 - y, x
    return y0 + y1 - y, x0 + x1 - x  # rot180


def _tf_obj(t, cols):
    """cols: dict (y,x)->colour of one object. Returns transformed dict (same bbox)."""
    y0, x0, y1, x1 = _bbox(list(cols))
    return {_tf_cell(t, y, x, y0, x0, y1, x1): c for (y, x), c in cols.items()}


def _asym(t, cols):
    y0, x0, _, _ = _bbox(list(cols))
    a = {(y - y0, x - x0): c for (y, x), c in cols.items()}
    b = _tf_obj(t, a)
    return a != b


def _separators(g, L):
    """Row and column index ranges of the cells of a grid split by full lines of colour L."""
    h, w = len(g), len(g[0])
    srow = [y for y in range(h) if all(v == L for v in g[y])]
    scol = [x for x in range(w) if all(g[y][x] == L for y in range(h))]

    def ranges(seps, n):
        out, start = [], 0
        for s in seps + [n]:
            if s > start:
                out.append((start, s))
            start = s + 1
        return out
    return ranges(srow, h), ranges(scol, w)


def _cell_grid(R, C, s, L):
    H, W = R * s + R - 1, C * s + C - 1
    g = blank(H, W)
    for i in range(1, R):
        for x in range(W):
            g[i * (s + 1) - 1][x] = L
    for j in range(1, C):
        for y in range(H):
            g[y][j * (s + 1) - 1] = L
    return g


def _full3x3_shape(r, minc=3):
    """A shape inside a 3x3 box that contains the centre and spans the full 3x3 bounding box."""
    for _ in range(50):
        cells = {(1, 1)}
        for y in range(3):
            for x in range(3):
                if r.random() < 0.5:
                    cells.add((y, x))
        if len(cells) >= minc and shape_hw(_norm(cells)) == (3, 3) and _norm(cells) == frozenset(cells):
            # 8-connected?
            comp = components([[1 if (y, x) in cells else 0 for x in range(3)] for y in range(3)], diag=True)
            if len(comp) == 1:
                return cells
    return None


def _shape(r, mh, mw, minc=3):
    """rand_shape retried until it has at least minc cells."""
    for _ in range(50):
        s = rand_shape(r, mh, mw, minc)
        if len(s) >= minc:
            return s
    return None


def _nonrect_shape(r, mh, mw, minc=3):
    for _ in range(50):
        s = rand_shape(r, mh, mw, minc)
        if len(s) >= minc and not _is_rect(s):
            return s
    return None


# ================================================================ bridge-lines

@blind("bridge-lines")
def b_l_path(rng, level):
    """One pixel of colour A and one of colour B (not in the same row or column). Draw an L-shaped path in
    colour P starting next to A: along A's row until B's column, then along that column until just before B.
    From level 2 there are scattered distractor pixels that stay; the path never crosses them."""
    a, b, p = colors(rng, 3)
    dist = colors(rng, 2, avoid=(0, a, b, p))

    def sampler(r):
        h, w = size_for(r, level, 5)
        g = blank(h, w)
        ya, xa, yb, xb = r.randrange(h), r.randrange(w), r.randrange(h), r.randrange(w)
        if abs(ya - yb) < 2 or abs(xa - xb) < 2:
            return None
        g[ya][xa] = a
        g[yb][xb] = b
        if level >= 2:
            for _ in range(r.randint(2, 2 + 2 * level)):
                y, x = r.randrange(h), r.randrange(w)
                if g[y][x] == 0:
                    g[y][x] = r.choice(dist)
        return g

    def rule(g):
        pa, pb = _find(g, a), _find(g, b)
        if len(pa) != 1 or len(pb) != 1:
            return None
        (ya, xa), (yb, xb) = pa[0], pb[0]
        sx = 1 if xb > xa else -1
        sy = 1 if yb > ya else -1
        path = [(ya, x) for x in range(xa + sx, xb + sx, sx)] + [(y, xb) for y in range(ya + sy, yb, sy)]
        o = copy(g)
        for y, x in path:
            if g[y][x] != 0:
                return None
            o[y][x] = p
        return o
    return sampler, rule, {}


@blind("bridge-lines")
def b_bridge_blocks(rng, level):
    """Solid rectangles. Two rectangles that share some rows (or columns) and face each other across an empty
    gap are joined: the gap cells in the shared rows (columns) are filled with colour X. From level 2 a third
    rectangle shares no rows or columns with the others and is not joined."""
    X = colors(rng, 1)[0]

    def rect(y, x, hh, ww):
        return {(y + i, x + j) for i in range(hh) for j in range(ww)}

    def sampler(r):
        h, w = size_for(r, level, 8)
        mx = 2 + level
        h1, w1, h2, w2 = [r.randint(1, mx) for _ in range(4)]
        y1 = r.randint(0, h - h1)
        x1 = r.randint(0, max(0, w - w1 - w2 - 2))
        x2 = r.randint(x1 + w1 + 1, w - w2) if x1 + w1 + 1 <= w - w2 else None
        if x2 is None:
            return None
        lo, hi = max(0, y1 - h2 + 1), min(h - h2, y1 + h1 - 1)
        if lo > hi:
            return None
        y2 = r.randint(lo, hi)
        cs = colors(r, 3, avoid=(0, X))
        rects = [(rect(y1, x1, h1, w1), cs[0]), (rect(y2, x2, h2, w2), cs[1])]
        if level >= 2:
            h3, w3 = r.randint(1, mx), r.randint(1, mx)
            y3, x3 = r.randint(0, h - h3), r.randint(0, w - w3)
            r3 = rect(y3, x3, h3, w3)
            for rr, _ in rects:
                ys = {y for y, x in rr}
                xs = {x for y, x in rr}
                if ys & {y for y, x in r3} or xs & {x for y, x in r3}:
                    return None
            rects.append((r3, cs[2]))
        g = blank(h, w)
        for cells, c in rects:
            for y, x in cells:
                g[y][x] = c
        if r.random() < 0.5:
            g = transpose(g)
        return g

    def rule(g):
        comps = components(g)
        if any(not _is_rect(p) for c, p in comps) or any(c == X for c, p in comps):
            return None
        o = copy(g)
        n = 0
        for i in range(len(comps)):
            for j in range(i + 1, len(comps)):
                A, B = comps[i][1], comps[j][1]
                ay0, ax0, ay1, ax1 = _bbox(A)
                by0, bx0, by1, bx1 = _bbox(B)
                rows = range(max(ay0, by0), min(ay1, by1) + 1)
                cols = range(max(ax0, bx0), min(ax1, bx1) + 1)
                if len(rows) and len(cols):
                    return None
                if len(rows):
                    lo, hi = (ax1, bx0) if ax1 < bx0 else (bx1, ax0)
                    cells = [(y, x) for y in rows for x in range(lo + 1, hi)]
                elif len(cols):
                    lo, hi = (ay1, by0) if ay1 < by0 else (by1, ay0)
                    cells = [(y, x) for x in cols for y in range(lo + 1, hi)]
                else:
                    continue
                if any(g[y][x] != 0 for y, x in cells):
                    continue
                for y, x in cells:
                    o[y][x] = X
                    n += 1
        return o if n else None
    return sampler, rule, {}


@blind("bridge-lines")
def b_shoot_to_wall(rng, level):
    """A full line of colour W lies along one edge of the grid (the edge changes between examples). Every
    pixel of colour C shoots a line of its colour straight toward the wall, stopping just before it. From
    level 1 pixels of colour D are also present and do not shoot."""
    W, C, D = colors(rng, 3)

    def sampler(r):
        h, w = size_for(r, level, 6)
        g = blank(h, w)
        for x in range(w):
            g[h - 1][x] = W
        n = r.randint(2, 2 + level)
        cols = r.sample(range(w), min(w, n + (r.randint(1, 2) if level >= 1 else 0)))
        for i, x in enumerate(cols):
            y = r.randint(0, h - 3)
            g[y][x] = C if i < n else D
        if level >= 3:
            for _ in range(2):
                y, x = r.randint(0, h - 3), r.randrange(w)
                if g[y][x] == 0 and x not in cols[:n]:
                    g[y][x] = D
        return _rot_k(g, r.randrange(4))

    def rule(g):
        h, w = len(g), len(g[0])
        for k in range(4):
            gg = _rot_k(g, k)
            if all(v == W for v in gg[-1]):
                break
        else:
            return None
        o = copy(gg)
        H = len(gg)
        for y, x in _find(gg, C):
            for yy in range(y + 1, H - 1):
                if gg[yy][x] != 0:
                    return None
                o[yy][x] = C
        return _rot_k(o, 4 - k)
    return sampler, rule, {}


# ================================================================ path

@blind("path")
def b_diagonal_bounce(rng, level):
    """A narrow grid with one pixel in a bottom corner. From it a diagonal line goes upward, away from the
    side wall it starts on, bouncing off the left and right edges, until it reaches the top row."""
    def sampler(r):
        w = r.randint(2, 3 + level)
        h = r.randint(w + 2, [8, 12, 16, 22][level])
        g = blank(h, w)
        g[h - 1][r.choice([0, w - 1])] = r.choice(range(1, 10))
        return g

    def rule(g):
        h, w = len(g), len(g[0])
        pts = [(y, x) for y in range(h) for x in range(w) if g[y][x]]
        if len(pts) != 1 or pts[0][0] != h - 1 or w < 2:
            return None
        y, x = pts[0]
        c = g[y][x]
        dx = 1 if x < w - 1 else -1
        o = copy(g)
        while y > 0:
            if not (0 <= x + dx < w):
                dx = -dx
            y, x = y - 1, x + dx
            o[y][x] = c
        return o
    return sampler, rule, {}


@blind("path")
def b_turning_path(rng, level):
    """A start pixel of colour S and obstacle pixels of colour O. A line of colour S leaves the start in a
    fixed direction. Whenever the next cell is an obstacle it turns 90 degrees (always the same way, clockwise
    or anticlockwise), and it stops when it reaches the edge of the grid."""
    S, O = colors(rng, 2)
    d0 = rng.randrange(4)
    turn = rng.choice([1, -1])
    need = 1 if level < 2 else 2

    def sampler(r):
        h, w = size_for(r, level, 7)
        g = blank(h, w)
        y, x = r.randrange(h), r.randrange(w)
        g[y][x] = S
        d = d0
        for _ in range(need):
            dy, dx = DIRS4[d]
            k = r.randint(3, max(3, max(h, w) // 2))
            y, x = y + dy * (k - 1), x + dx * (k - 1)
            oy, ox = y + dy, x + dx
            if not _in(g, oy, ox) or g[oy][ox] != 0:
                return None
            g[oy][ox] = O
            d = (d + turn) % 4
        for _ in range(r.randint(1, 2 + 2 * level)):
            y, x = r.randrange(h), r.randrange(w)
            if g[y][x] == 0:
                g[y][x] = O
        return g

    def rule(g):
        st = _find(g, S)
        if len(st) != 1:
            return None
        y, x = st[0]
        d = d0
        o = copy(g)
        seen = {(y, x)}
        turns = 0
        while True:
            for _ in range(4):
                dy, dx = DIRS4[d]
                ny, nx = y + dy, x + dx
                if _in(g, ny, nx) and g[ny][nx] == O:
                    d = (d + turn) % 4
                    turns += 1
                    continue
                break
            else:
                return None
            if not _in(g, ny, nx):
                break
            if (ny, nx) in seen:
                return None
            seen.add((ny, nx))
            y, x = ny, nx
            o[y][x] = S
        return o if turns >= need else None
    return sampler, rule, {}


# ================================================================ census

@blind("census")
def b_more_objects_color(rng, level):
    """Objects of two colours. The output is a 1x1 grid with the colour that has more separate objects
    (not more cells)."""
    def sampler(r):
        h, w = size_for(r, level, 7)
        ca, cb = colors(r, 2)
        na = r.randint(2, 3 + level)
        nb = r.randint(1, na - 1)
        small = r.random() < 0.6
        shapes = [(rand_shape(r, 2, 2) if small else rand_shape(r, 3, 3), ca) for _ in range(na)]
        shapes += [(rand_shape(r, 3, 3, minc=4 if small else 1), cb) for _ in range(nb)]
        r.shuffle(shapes)
        res = place_objects(r, h, w, shapes)
        return res and res[0]

    def rule(g):
        cnt = {}
        for c, p in components(g, diag=True):
            cnt[c] = cnt.get(c, 0) + 1
        if len(cnt) != 2 or len(set(cnt.values())) != 2:
            return None
        return [[max(cnt, key=cnt.get)]]
    return sampler, rule, {}


@blind("census")
def b_object_count_histogram(rng, level):
    """Objects of several colours. The output has one row per colour, ordered by how many objects of that
    colour there are (most first); row i holds that colour repeated once per object, padded with
    background to the width of the longest row."""
    def sampler(r):
        h, w = size_for(r, level, 8)
        k = r.randint(2, 3 if level < 2 else 4)
        cs = colors(r, k)
        counts = r.sample(range(1, 5 + level // 2), k)
        shapes = [(rand_shape(r, 2, 3), c) for c, n in zip(cs, counts) for _ in range(n)]
        r.shuffle(shapes)
        res = place_objects(r, h, w, shapes)
        return res and res[0]

    def rule(g):
        cnt = {}
        for c, p in components(g, diag=True):
            cnt[c] = cnt.get(c, 0) + 1
        if len(cnt) < 2 or len(set(cnt.values())) != len(cnt):
            return None
        order = sorted(cnt, key=lambda c: -cnt[c])
        m = cnt[order[0]]
        return [[c] * cnt[c] + [0] * (m - cnt[c]) for c in order]
    return sampler, rule, {}


# ================================================================ progression

@blind("progression")
def b_staircase_grow(rng, level):
    """A 1xW row (W even) whose first k cells are coloured. The output has W/2 rows; row i has k+i coloured
    cells from the left."""
    def sampler(r):
        W = 2 * r.randint(2, [4, 5, 6, 7][level])
        k = r.randint(1, W // 2)
        c = r.randint(1, 9)
        return [[c] * k + [0] * (W - k)]

    def rule(g):
        row = g[0]
        if len(g) != 1:
            return None
        W = len(row)
        k = sum(1 for v in row if v)
        if k == 0 or any(v == 0 for v in row[:k]) or W % 2:
            return None
        c = row[0]
        return [[c] * (k + i) + [0] * (W - k - i) for i in range(W // 2)]
    return sampler, rule, {}


@blind("progression")
def b_spaced_progression(rng, level):
    """Pairs of same-coloured pixels lying on a line (row, column or diagonal; level 0 rows and columns only)
    with a gap between them. Each pair's pattern is continued in both directions with the same spacing
    until the edge of the grid."""
    dirs = DIRS4 if level == 0 else DIRS8

    def sampler(r):
        h, w = size_for(r, level, 8)
        g = blank(h, w)
        n = [1, 2, 2, 3][level]
        for c in colors(r, n):
            for _ in range(30):
                dy, dx = r.choice(dirs)
                d = r.randint(2, 3)
                y, x = r.randrange(h), r.randrange(w)
                y2, x2 = y + dy * d, x + dx * d
                if _in(g, y2, x2) and g[y][x] == 0 and g[y2][x2] == 0:
                    g[y][x] = g[y2][x2] = c
                    break
            else:
                return None
        return g

    def rule(g):
        byc = {}
        for y in range(len(g)):
            for x in range(len(g[0])):
                if g[y][x]:
                    byc.setdefault(g[y][x], []).append((y, x))
        o = copy(g)
        added = 0
        for c, pts in byc.items():
            if len(pts) != 2:
                return None
            (y1, x1), (y2, x2) = pts
            dy, dx = y2 - y1, x2 - x1
            if not (dy == 0 or dx == 0 or abs(dy) == abs(dx)):
                return None
            d = max(abs(dy), abs(dx))
            if d < 2:
                return None
            sy, sx = (dy > 0) - (dy < 0), (dx > 0) - (dx < 0)
            for (y, x), s in (((y2, x2), 1), ((y1, x1), -1)):
                while True:
                    y, x = y + s * sy * d, x + s * sx * d
                    if not _in(g, y, x):
                        break
                    if o[y][x] not in (0, c) or g[y][x] != 0:
                        return None
                    o[y][x] = c
                    added += 1
        return o if added else None
    return sampler, rule, {}


@blind("progression")
def b_extrude_repeat(rng, level):
    """Every object is copied again and again in one fixed direction, each copy one cell apart from the
    previous one (shifted by the object's width or height plus one), until the copies run off the grid
    (the last copy may be cut off)."""
    dy, dx = rng.choice(DIRS4)

    def sampler(r):
        h, w = size_for(r, level, 7)
        n = 1 + level // 2
        shapes = []
        for c in colors(r, n):
            s = rand_shape(r, 3, 3, minc=2)
            if level >= 3:
                c2 = colors(r, 1, avoid=(0, c))[0]
                cm = {p: r.choice([c, c2]) for p in s}
                shapes.append((s, lambda y, x, cm=cm: cm[(y, x)]))
            else:
                shapes.append((s, c))
        res = place_objects(r, h, w, shapes)
        return res and res[0]

    def rule(g):
        h, w = len(g), len(g[0])
        o = copy(g)
        drawn = 0
        for _, pts in components_multi(g):
            y0, x0, y1, x1 = _bbox(pts)
            sy, sx = dy * (y1 - y0 + 2), dx * (x1 - x0 + 2)
            k = 1
            while True:
                cells = [(y + k * sy, x + k * sx, g[y][x]) for y, x in pts]
                vis = [(y, x, c) for y, x, c in cells if _in(g, y, x)]
                if not vis:
                    break
                for y, x, c in vis:
                    if o[y][x] != 0:
                        return None
                    o[y][x] = c
                    drawn += 1
                k += 1
        return o if drawn else None
    return sampler, rule, {}


# ================================================================ correspondence

@blind("correspondence")
def b_move_to_marker(rng, level):
    """Each object (a 3x3 shape with a filled centre) has a single pixel of the same colour somewhere else.
    The object moves so that its centre lands on that pixel. From level 2, scattered pixels of a colour that
    has no object stay where they are."""
    noise_c = colors(rng, 1)[0]

    def sampler(r):
        h, w = size_for(r, level, 8)
        k = [1, 2, 2, 3][level]
        cs = colors(r, k, avoid=(0, noise_c))
        shapes = []
        for c in cs:
            s = _full3x3_shape(r)
            if s is None:
                return None
            box = {(y, x) for y in range(3) for x in range(3)}
            shapes.append((box, lambda y, x, s=s, c=c: c if (y, x) in s else 0))
            shapes.append((box, lambda y, x, c=c: c if (y, x) == (1, 1) else 0))
        r.shuffle(shapes)
        res = place_objects(r, h, w, shapes, gap=0)
        if not res:
            return None
        g = res[0]
        if level >= 2:
            for _ in range(r.randint(1, 3)):
                y, x = r.randrange(h), r.randrange(w)
                if all(not _in(g, y + a, x + b) or g[y + a][x + b] == 0 for a in (-1, 0, 1) for b in (-1, 0, 1)):
                    g[y][x] = noise_c
        return g

    def rule(g):
        byc = {}
        for c, pts in components(g, diag=True):
            byc.setdefault(c, []).append(pts)
        o = copy(g)
        moves = []
        for c, comps in byc.items():
            if c == noise_c:
                continue
            if len(comps) != 2:
                return None
            comps.sort(key=len)
            mk, ob = comps
            if len(mk) != 1 or len(ob) < 3:
                return None
            y0, x0, y1, x1 = _bbox(ob)
            if (y1 - y0, x1 - x0) != (2, 2) or g[y0 + 1][x0 + 1] != c:
                return None
            my, mx = mk[0]
            moves.append((c, [(y - y0 - 1 + my, x - x0 - 1 + mx) for y, x in ob], ob))
        if not moves:
            return None
        for c, new, old in moves:
            for y, x in old:
                o[y][x] = 0
        for c, new, old in moves:
            for y, x in new:
                if not _in(g, y, x) or (o[y][x] != 0 and g[y][x] != c):
                    return None
                o[y][x] = c
        return o
    return sampler, rule, {}


@blind("correspondence")
def b_shape_into_hole(rng, level):
    """A solid block of colour A has an enclosed hole, and a loose piece of colour B has exactly the hole's
    shape. The piece moves into the hole (the hole becomes B and the piece's old place becomes background).
    From level 2 a second B piece with a different shape stays put."""
    A, B = colors(rng, 2)

    def sampler(r):
        h, w = size_for(r, level, 9)
        m = 3 if level < 2 else 4
        S = rand_shape(r, m, m, minc=2)
        sh, sw = shape_hw(S)
        bh, bw = sh + 2 + r.randint(0, 2), sw + 2 + r.randint(0, 2)
        oy, ox = r.randint(1, bh - sh - 1), r.randint(1, bw - sw - 1)
        hole = {(y + oy, x + ox) for y, x in S}
        block = {(y, x) for y in range(bh) for x in range(bw)}
        shapes = [(block, lambda y, x: 0 if (y, x) in hole else A), (S, B)]
        if level >= 2:
            D = rand_shape(r, m, m, minc=2)
            if _norm(D) == _norm(S):
                return None
            shapes.append((D, B))
        res = place_objects(r, h, w, shapes)
        return res and res[0]

    def rule(g):
        comps = components(g, diag=False)
        blocks = [p for c, p in comps if c == A]
        if len(blocks) != 1:
            return None
        y0, x0, y1, x1 = _bbox(blocks[0])
        hole = [(y, x) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1) if g[y][x] == 0]
        if not hole:
            return None
        hs = _norm(hole)
        pieces = [p for c, p in components(g, diag=True) if c == B and _norm(p) == hs]
        if len(pieces) != 1:
            return None
        o = copy(g)
        for y, x in pieces[0]:
            o[y][x] = 0
        for y, x in hole:
            o[y][x] = B
        return o
    return sampler, rule, {}


@blind("correspondence")
def b_shape_match_recolor(rng, level):
    """Coloured example shapes (each colour once) and grey shapes of colour G. Each grey shape that is an
    exact copy (same orientation) of an example shape takes that example's colour. From level 2 some grey
    shapes match nothing and stay grey."""
    G = colors(rng, 1)[0]

    def sampler(r):
        h, w = size_for(r, level, 9)
        k = 2 if level < 2 else 3
        cs = colors(r, k, avoid=(0, G))
        ex = []
        for _ in range(k):
            for _ in range(20):
                s = _shape(r, 3, 3)
                if s and not any(_norm(s) == _norm(e) for e in ex):
                    break
            else:
                return None
            ex.append(s)
        shapes = [(s, c) for s, c in zip(ex, cs)]
        for s in ex:
            for _ in range(r.randint(1, 2)):
                shapes.append((s, G))
        if level >= 2:
            for _ in range(r.randint(1, 2)):
                s = _shape(r, 3, 3)
                if not s or any(_norm(s) == _norm(e) for e in ex):
                    return None
                shapes.append((s, G))
        r.shuffle(shapes)
        res = place_objects(r, h, w, shapes)
        return res and res[0]

    def rule(g):
        comps = components(g, diag=True)
        key = {}
        for c, p in comps:
            if c != G:
                n = _norm(p)
                if n in key:
                    return None
                key[n] = c
        o = copy(g)
        n = 0
        for c, p in comps:
            if c == G and _norm(p) in key:
                for y, x in p:
                    o[y][x] = key[_norm(p)]
                n += 1
        return o if n else None
    return sampler, rule, {}


# ================================================================ per-object

@blind("per-object")
def b_flip_each_object(rng, level):
    """Each object is mirrored in place within its own bounding box (the same mirror for every object:
    left-right, up-down, or a half turn). From level 1 objects have two colours."""
    t = rng.choice(['lr', 'ud'] if level == 0 else ['lr', 'ud', 'rot180'])

    def sampler(r):
        h, w = size_for(r, level, 6)
        n = 1 + level
        shapes = []
        for _ in range(n):
            s = rand_shape(r, 3, 4, minc=3)
            c1, c2 = colors(r, 2)
            cm = {p: (r.choice([c1, c2]) if level >= 1 else c1) for p in s}
            if not _asym(t, cm):
                return None
            shapes.append((s, lambda y, x, cm=cm: cm[(y, x)]))
        res = place_objects(r, h, w, shapes)
        return res and res[0]

    def rule(g):
        o = blank(len(g), len(g[0]))
        for _, pts in components_multi(g):
            for (y, x), c in _tf_obj(t, {p: g[p[0]][p[1]] for p in pts}).items():
                if o[y][x] != 0:
                    return None
                o[y][x] = c
        return o
    return sampler, rule, {}


@blind("per-object")
def b_transform_by_color(rng, level):
    """Objects of colour A are mirrored one way in place, objects of colour B another way (left-right,
    up-down or a half turn, fixed per task). From level 2 objects of a third colour C stay unchanged."""
    A, B, C = colors(rng, 3)
    ta, tb = rng.sample(['lr', 'ud', 'rot180'], 2)
    tf = {A: ta, B: tb}

    def sampler(r):
        h, w = size_for(r, level, 7)
        spec = [A] * r.randint(1, 1 + level // 2) + [B] * r.randint(1, 1 + level // 2)
        if level >= 2:
            spec += [C] * r.randint(1, 2)
        shapes = []
        for c in spec:
            for _ in range(20):
                s = rand_shape(r, 3, 3, minc=3)
                cm = {p: c for p in s}
                if c == C and (_asym('lr', cm) or _asym('ud', cm)):
                    break
                if c != C and _asym(tf[c], cm):
                    break
            else:
                return None
            shapes.append((s, c))
        r.shuffle(shapes)
        res = place_objects(r, h, w, shapes)
        return res and res[0]

    def rule(g):
        o = blank(len(g), len(g[0]))
        for c, pts in components(g, diag=True):
            cm = {p: c for p in pts}
            if c in tf:
                cm = _tf_obj(tf[c], cm)
            for (y, x), v in cm.items():
                if o[y][x] != 0:
                    return None
                o[y][x] = v
        return o
    return sampler, rule, {}


# ================================================================ cell-grids

@blind("cell-grids")
def b_fill_cells_by_pixel(rng, level):
    """A grid of equal cells separated by lines of colour L. Each cell that contains coloured pixels (one
    colour per cell; one pixel before level 2, several from level 2) is filled entirely with that colour."""
    L = colors(rng, 1)[0]

    def sampler(r):
        R, C = r.randint(2, 3 + level), r.randint(2, 3 + level)
        s = r.randint(2, 3 + level // 2)
        if R * (s + 1) > 31 or C * (s + 1) > 31:
            return None
        g = _cell_grid(R, C, s, L)
        n = 0
        for i in range(R):
            for j in range(C):
                if r.random() < 0.45:
                    c = colors(r, 1, avoid=(0, L))[0]
                    for _ in range(1 if level < 2 else r.randint(1, 3)):
                        g[i * (s + 1) + r.randrange(s)][j * (s + 1) + r.randrange(s)] = c
                    n += 1
        return g if n else None

    def rule(g):
        rows, cols = _separators(g, L)
        o = copy(g)
        for y0, y1 in rows:
            for x0, x1 in cols:
                cs = {g[y][x] for y in range(y0, y1) for x in range(x0, x1)} - {0}
                if len(cs) > 1:
                    return None
                if cs:
                    c = cs.pop()
                    for y in range(y0, y1):
                        for x in range(x0, x1):
                            o[y][x] = c
        return o
    return sampler, rule, {}


@blind("cell-grids")
def b_cell_cross(rng, level):
    """A grid of equal cells separated by lines of colour L. One cell (two from level 2) is filled with
    colour M. Every other cell in the same row of cells or column of cells is filled with colour X. From
    level 3 stray pixels of colour D appear in some cells; they are covered if their cell is filled."""
    L, M, X, D = colors(rng, 4)

    def sampler(r):
        R, C = r.randint(3, 4 + level), r.randint(3, 4 + level)
        s = r.randint(1, 2 + level // 2)
        if R * (s + 1) > 31 or C * (s + 1) > 31:
            return None
        g = _cell_grid(R, C, s, L)
        k = 1 if level < 2 else 2
        cells = r.sample([(i, j) for i in range(R) for j in range(C)], k)
        for i, j in cells:
            for y in range(s):
                for x in range(s):
                    g[i * (s + 1) + y][j * (s + 1) + x] = M
        if level >= 3:
            for _ in range(r.randint(1, 4)):
                i, j = r.randrange(R), r.randrange(C)
                if (i, j) not in cells:
                    g[i * (s + 1) + r.randrange(s)][j * (s + 1) + r.randrange(s)] = D
        return g

    def rule(g):
        rows, cols = _separators(g, L)
        marked = [(i, j) for i, (y0, y1) in enumerate(rows) for j, (x0, x1) in enumerate(cols)
                  if all(g[y][x] == M for y in range(y0, y1) for x in range(x0, x1))]
        if not marked:
            return None
        o = copy(g)
        for i, (y0, y1) in enumerate(rows):
            for j, (x0, x1) in enumerate(cols):
                if (i, j) in marked:
                    continue
                if any(i == a or j == b for a, b in marked):
                    for y in range(y0, y1):
                        for x in range(x0, x1):
                            o[y][x] = X
        return o
    return sampler, rule, {}


@blind("cell-grids")
def b_densest_panel(rng, level):
    """Several equal panels separated by lines of colour L (side by side or stacked). The output is the
    panel with the most coloured cells."""
    L = colors(rng, 1)[0]

    def sampler(r):
        k = 3 if level < 2 else 4
        s = r.randint(3, 3 + level)
        t = r.randint(3, 3 + level)
        panels = []
        for _ in range(k):
            c = colors(r, 1, avoid=(0, L))[0]
            p = blank(s, t)
            dens = r.uniform(0.15, 0.7)
            for y in range(s):
                for x in range(t):
                    if r.random() < dens:
                        p[y][x] = c
            panels.append(p)
        g = [row[:] for row in panels[0]]
        for p in panels[1:]:
            g = [a + [L] + b for a, b in zip(g, p)]
        if r.random() < 0.5:
            g = transpose(g)
        return g

    def rule(g):
        rows, cols = _separators(g, L)
        if len(rows) > 1 and len(cols) > 1:
            return None
        panels = [[g[y][x0:x1] for y in range(y0, y1)] for y0, y1 in rows for x0, x1 in cols]
        if len(panels) < 2:
            return None
        cnt = [sum(1 for row in p for v in row if v) for p in panels]
        m = max(cnt)
        if cnt.count(m) != 1:
            return None
        return panels[cnt.index(m)]
    return sampler, rule, {}


# ================================================================ overlay

@blind("overlay")
def b_overlay_priority(rng, level):
    """Two panels (three from level 2), separated by a line of colour L, each drawn in its own colour. The
    output overlays all panels; where several panels have a coloured cell, a fixed colour priority decides
    which colour shows."""
    k = 2 if level < 2 else 3
    cs = colors(rng, k + 1)
    L, pcs = cs[-1], cs[:k]
    prio = rng.sample(pcs, k)
    vertical = rng.random() < 0.5

    def sampler(r):
        s, t = r.randint(3, 4 + level), r.randint(3, 4 + level)
        panels = []
        for c in pcs:
            d = r.uniform(0.3, 0.6)
            panels.append([[c if r.random() < d else 0 for _ in range(t)] for _ in range(s)])
        g = panels[0]
        for p in panels[1:]:
            g = [a + [L] + b for a, b in zip(g, p)]
        return transpose(g) if vertical else g

    def rule(g):
        gg = transpose(g) if vertical else g
        rows, cols = _separators(gg, L)
        if len(rows) != 1 or len(cols) != k:
            return None
        y0, y1 = rows[0]
        panels = [[gg[y][x0:x1] for y in range(y0, y1)] for x0, x1 in cols]
        s, t = len(panels[0]), len(panels[0][0])
        o = blank(s, t)
        for y in range(s):
            for x in range(t):
                present = {p[y][x] for p in panels} - {0}
                for c in prio:
                    if c in present:
                        o[y][x] = c
                        break
        return transpose(o) if vertical else o
    return sampler, rule, {}


@blind("overlay")
def b_overlay_by_position(rng, level):
    """Several 3x3 patches of different colours lie in separate columns of the grid. The output is a 3x3
    grid that stacks all patches on top of each other; the patches are laid down from left to right, and a
    fixed rule per task says whether the rightmost or the leftmost patch ends up on top."""
    right_on_top = rng.random() < 0.5

    def sampler(r):
        h, w = size_for(r, level, 7)
        k = r.randint(2, min(4, 2 + level))
        if 4 * k - 1 > w:
            return None
        g = blank(h, w)
        free = w - (4 * k - 1)
        cuts = sorted(r.randint(0, free) for _ in range(k))
        for i, c in enumerate(colors(r, k)):
            s = _full3x3_shape(r, minc=4)
            if s is None:
                return None
            yy, xx = r.randint(0, h - 3), 4 * i + cuts[i]
            for y, x in s:
                g[yy + y][xx + x] = c
        return g

    def rule(g):
        boxes = [_bbox(p) for _, p in components_multi(g)]
        boxes.sort(key=lambda b: b[1])
        if len(boxes) < 2 or any((b[2] - b[0], b[3] - b[1]) != (2, 2) for b in boxes):
            return None
        if any(boxes[i][3] >= boxes[i + 1][1] for i in range(len(boxes) - 1)):
            return None
        order = boxes if right_on_top else boxes[::-1]
        o = blank(3, 3)
        for y0, x0, _, _ in order:
            for y in range(3):
                for x in range(3):
                    if g[y0 + y][x0 + x]:
                        o[y][x] = g[y0 + y][x0 + x]
        return o
    return sampler, rule, {}


# ================================================================ region-swap

@blind("region-swap")
def b_swap_object_colors(rng, level):
    """Every object is made of exactly two colours. Inside each object the two colours trade places."""
    def sampler(r):
        h, w = size_for(r, level, 6)
        shapes = []
        for _ in range(r.randint(1, 2 + level)):
            s = _shape(r, 3, 4)
            if s is None:
                return None
            c1, c2 = colors(r, 2)
            pts = sorted(s)
            r.shuffle(pts)
            cm = {p: (c1 if i == 0 else c2 if i == 1 else r.choice([c1, c2])) for i, p in enumerate(pts)}
            shapes.append((s, lambda y, x, cm=cm: cm[(y, x)]))
        res = place_objects(r, h, w, shapes)
        return res and res[0]

    def rule(g):
        o = copy(g)
        for _, pts in components_multi(g):
            cs = {g[y][x] for y, x in pts}
            if len(cs) != 2:
                return None
            a, b = cs
            for y, x in pts:
                o[y][x] = b if g[y][x] == a else a
        return o
    return sampler, rule, {}


@blind("region-swap")
def b_reverse_layers(rng, level):
    """Rectangles made of concentric rings of colour (outermost ring, next ring, ..., centre). In each
    rectangle the order of the ring colours is reversed, so the centre colour becomes the outer ring."""
    def sampler(r):
        h, w = size_for(r, level, 7)
        shapes = []
        for _ in range(1 + level // 2):
            hh, ww = r.randint(3, 5 + level), r.randint(3, 5 + level)
            nl = (min(hh, ww) + 1) // 2
            cs = [r.randint(1, 9) for _ in range(nl)]
            if any(cs[i] == cs[i + 1] for i in range(nl - 1)) or cs == cs[::-1]:
                return None
            box = {(y, x) for y in range(hh) for x in range(ww)}
            shapes.append((box, lambda y, x, cs=cs, hh=hh, ww=ww: cs[min(y, x, hh - 1 - y, ww - 1 - x)]))
        res = place_objects(r, h, w, shapes)
        return res and res[0]

    def rule(g):
        o = copy(g)
        for _, pts in components_multi(g):
            y0, x0, y1, x1 = _bbox(pts)
            hh, ww = y1 - y0 + 1, x1 - x0 + 1
            if len(pts) != hh * ww:
                return None
            lay = {}
            for y, x in pts:
                d = min(y - y0, x - x0, y1 - y, x1 - x)
                if lay.setdefault(d, g[y][x]) != g[y][x]:
                    return None
            n = len(lay)
            for y, x in pts:
                d = min(y - y0, x - x0, y1 - y, x1 - x)
                o[y][x] = lay[n - 1 - d]
        return o
    return sampler, rule, {}


# ================================================================ key-rules

@blind("key-rules")
def b_key_color_filter(rng, level):
    """The top row holds a single key pixel in its first cell, and the second row is a full line of colour
    L. Below is a picture of objects in several colours. The output is that picture (without the two header
    rows) keeping only the objects of the key colour."""
    L = colors(rng, 1)[0]

    def sampler(r):
        h, w = size_for(r, level, 6)
        cs = colors(r, r.randint(2, 2 + level // 2 + 1), avoid=(0, L))
        shapes = [(rand_shape(r, 3, 3), c) for c in cs for _ in range(r.randint(1, 2 + level // 2))]
        r.shuffle(shapes)
        res = place_objects(r, h, w, shapes)
        if not res:
            return None
        key = r.choice(cs)
        return [[key] + [0] * (w - 1), [L] * w] + res[0]

    def rule(g):
        if len(g) < 3 or any(v != L for v in g[1]) or any(g[0][1:]) or g[0][0] == 0:
            return None
        k = g[0][0]
        return [[v if v == k else 0 for v in row] for row in g[2:]]
    return sampler, rule, {}


@blind("key-rules")
def b_key_shape_filter(rng, level):
    """On the left is a key area (a vertical line of colour L closes it) holding one shape. To the right are
    objects of many shapes and colours. The output is the right-hand part keeping only the objects with
    exactly the key's shape (same orientation), in their own colours."""
    L = colors(rng, 1)[0]

    def sampler(r):
        h, w = size_for(r, level, 7)
        K = _shape(r, 3, 3)
        if K is None:
            return None
        nk = r.randint(1, 2 + level // 2)
        nd = r.randint(1, 2 + level)
        shapes = [(K, colors(r, 1, avoid=(0, L))[0]) for _ in range(nk)]
        for _ in range(nd):
            s = rand_shape(r, 3, 3, minc=2)
            if _norm(s) == _norm(K):
                return None
            shapes.append((s, colors(r, 1, avoid=(0, L))[0]))
        r.shuffle(shapes)
        res = place_objects(r, h, w, shapes)
        if not res:
            return None
        kc = colors(r, 1, avoid=(0, L))[0]
        key = blank(h, 5)
        for y, x in K:
            key[1 + y][1 + x] = kc
        return [a[:4] + [L] + b for a, b in zip(key, res[0])]

    def rule(g):
        if any(row[4] != L for row in g):
            return None
        kp = [(y, x) for y in range(len(g)) for x in range(4) if g[y][x]]
        if not kp:
            return None
        K = _norm(kp)
        body = [row[5:] for row in g]
        o = blank(len(body), len(body[0]))
        n = 0
        for c, p in components(body, diag=True):
            if _norm(p) == K:
                n += 1
                for y, x in p:
                    o[y][x] = c
        return o if n else None
    return sampler, rule, {}


# ================================================================ conjunction

@blind("conjunction")
def b_colour_and_rect(rng, level):
    """Objects of colours A and B, some solid rectangles and some not. Only objects that are both colour A
    and a solid rectangle are recoloured to P; everything else stays."""
    A, B, P = colors(rng, 3)

    def sampler(r):
        h, w = size_for(r, level, 8)
        spec = [(A, True), (A, False), (B, True)] + ([(B, False)] if level >= 1 else [])
        spec += [(r.choice([A, B]), r.random() < 0.5) for _ in range(level)]
        shapes = []
        for c, isr in spec:
            if isr:
                hh, ww = r.randint(1, 3), r.randint(1, 3)
                if hh * ww < 2:
                    hh = 2
                s = {(y, x) for y in range(hh) for x in range(ww)}
            else:
                s = _nonrect_shape(r, 3, 3)
                if s is None:
                    return None
            shapes.append((s, c))
        r.shuffle(shapes)
        res = place_objects(r, h, w, shapes)
        return res and res[0]

    def rule(g):
        o = copy(g)
        n = 0
        for c, p in components(g, diag=True):
            if c == A and _is_rect(p):
                n += 1
                for y, x in p:
                    o[y][x] = P
        return o if n else None
    return sampler, rule, {}


@blind("conjunction")
def b_contact_absorb(rng, level):
    """Shapes of one colour and single pixels of colour B. A shape that a B pixel touches (shares an edge
    with) turns entirely into colour B. Shapes with no B pixel touching them, and B pixels that touch
    nothing (from level 1), stay as they are."""
    B = colors(rng, 1)[0]

    def sampler(r):
        h, w = size_for(r, level, 8)
        A = colors(r, 1, avoid=(0, B))[0]
        n = r.randint(2, 3 + level)
        shapes = [(_shape(r, 3, 3, minc=2), A) for _ in range(n)]
        if any(sh is None for sh, _ in shapes):
            return None
        res = place_objects(r, h, w, shapes, gap=2)
        if not res:
            return None
        g, placed = res
        hit = r.sample(range(n), r.randint(1, n - 1))
        for i in hit:
            oy, ox, s, _ = placed[i]
            cand = sorted({(oy + y + dy, ox + x + dx) for y, x in s for dy, dx in DIRS4}
                          - {(oy + y, ox + x) for y, x in s})
            cand = [(y, x) for y, x in cand if _in(g, y, x)]
            if not cand:
                return None
            y, x = r.choice(cand)
            g[y][x] = B
        if level >= 1:
            for _ in range(r.randint(1, 1 + level)):
                y, x = r.randrange(h), r.randrange(w)
                if all(not _in(g, y + a, x + b) or g[y + a][x + b] == 0 for a in (-1, 0, 1) for b in (-1, 0, 1)):
                    g[y][x] = B
        return g

    def rule(g):
        o = copy(g)
        n = 0
        for c, p in components(g):
            if c == B:
                continue
            if any(_in(g, y + dy, x + dx) and g[y + dy][x + dx] == B for y, x in p for dy, dx in DIRS4):
                n += 1
                for y, x in p:
                    o[y][x] = B
        return o if n else None
    return sampler, rule, {}


# ================================================================ output-size

@blind("output-size")
def b_stack_objects_by_x(rng, level):
    """Several objects, each exactly three cells wide, with no two sharing a column. The output is three
    cells wide: the objects' bounding boxes stacked top to bottom in left-to-right order."""
    def sampler(r):
        h, w = size_for(r, level, 8)
        k = r.randint(2, min(5, 2 + level))
        if 4 * k - 1 > w:
            return None
        objs = []
        for c in colors(r, k):
            for _ in range(30):
                s = rand_shape(r, 3, 3, minc=3)
                if shape_hw(s)[1] == 3:
                    break
            else:
                return None
            objs.append((s, c))
        free = w - (4 * k - 1)
        cuts = sorted(r.randint(0, free) for _ in range(k))
        g = blank(h, w)
        x = 0
        for i, (s, c) in enumerate(objs):
            xx = x + cuts[i]
            sh = shape_hw(s)[0]
            yy = r.randint(0, h - sh)
            for y, dx in s:
                g[yy + y][xx + dx] = c
            x += 4
        return g

    def rule(g):
        comps = components_multi(g)
        boxes = sorted(_bbox(p) for _, p in comps)
        boxes.sort(key=lambda b: b[1])
        if len(boxes) < 2 or any(b[3] - b[1] != 2 for b in boxes):
            return None
        if any(boxes[i][3] >= boxes[i + 1][1] for i in range(len(boxes) - 1)):
            return None
        out = []
        for y0, x0, y1, x1 in boxes:
            out += [g[y][x0:x1 + 1] for y in range(y0, y1 + 1)]
        return out if len(out) <= 30 else None
    return sampler, rule, {}


@blind("output-size")
def b_crop_between_corners(rng, level):
    """A noisy picture with four pixels of colour M at the corners of a rectangle. The output is the part
    of the picture strictly inside those four corners."""
    M = colors(rng, 1)[0]

    def sampler(r):
        h, w = size_for(r, level, 8)
        cs = colors(r, r.randint(2, 4), avoid=(0, M))
        g = add_noise(r, blank(h, w), [0.15, 0.3, 0.45, 0.55][level], cs)
        y0, y1 = sorted(r.sample(range(h), 2))
        x0, x1 = sorted(r.sample(range(w), 2))
        if y1 - y0 < 3 or x1 - x0 < 3:
            return None
        for y, x in ((y0, x0), (y0, x1), (y1, x0), (y1, x1)):
            g[y][x] = M
        return g

    def rule(g):
        pts = _find(g, M)
        if len(pts) != 4:
            return None
        ys = sorted({y for y, x in pts})
        xs = sorted({x for y, x in pts})
        if len(ys) != 2 or len(xs) != 2:
            return None
        out = [row[xs[0] + 1:xs[1]] for row in g[ys[0] + 1:ys[1]]]
        if not out or not out[0] or all(v == 0 for row in out for v in row):
            return None
        return out
    return sampler, rule, {}
