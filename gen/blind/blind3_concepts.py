"""Blind set 3: procedural ARC-style task generators written only against gen/blind_api.py.

Every generator is registered with @blind(family) and named d_*. The rule each one implements is in its
docstring. Most generators build (input, output) pairs directly ({"paired": True}); several apply one
orientation per task (drawn from the task rng) to both grids so the same rule appears in different directions.
"""
from gen.blind_api import (blind, blank, copy, size_for, colors, rand_shape, shape_hw, place_objects, components,
                           rot90, fliplr, flipud, transpose)

GREY = 5
DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]          # up, down, left, right
OPP = {0: 1, 1: 0, 2: 3, 3: 2}


def _ident(g):
    return [r[:] for r in g]


def _r180(g):
    return rot90(rot90(g))


def _r270(g):
    return rot90(rot90(rot90(g)))


def _anti(g):
    return _r180(transpose(g))


ORIENTS = [_ident, rot90, _r180, _r270, fliplr, flipud, transpose, _anti]


def _paired(make, orient=None, tries=30):
    def sampler(r):
        for _ in range(tries):
            p = make(r)
            if p is not None:
                a, b = p
                if orient is not None:
                    a, b = orient(a), orient(b)
                return [a, b]
        return None
    return sampler, (lambda g: None), {"paired": True}


def _rect(h, w):
    return {(y, x) for y in range(h) for x in range(w)}


def _norm(s):
    y0 = min(y for y, x in s)
    x0 = min(x for y, x in s)
    return frozenset((y - y0, x - x0) for y, x in s)


def _d8(s):
    out = set()
    cur = set(s)
    for _ in range(4):
        cur = {(x, -y) for y, x in cur}
        out.add(_norm(cur))
        out.add(_norm({(y, -x) for y, x in cur}))
    return out


def _crop(cells, c):
    s = _norm(cells)
    h, w = shape_hw(s)
    g = blank(h, w)
    for y, x in s:
        g[y][x] = c
    return g


def _embed(big, small, oy, ox):
    for y, row in enumerate(small):
        for x, v in enumerate(row):
            if v:
                big[oy + y][ox + x] = v
    return big


def _fits(h, w, shapes, gap=1, frac=0.55):
    """Cheap area test before calling place_objects (which is slow when it fails)."""
    return sum((shape_hw(s)[0] + gap) * (shape_hw(s)[1] + gap) for s, c in shapes) <= frac * (h + gap) * (w + gap)


def _po(r, h, w, shapes, gap=1):
    if not _fits(h, w, shapes, gap, 0.55 if gap == 1 else 0.4):
        return None
    return place_objects(r, h, w, shapes, gap=gap)


def _place(r, h, w, shapes, gap=1):
    """place_objects that also returns the cell set of every placed shape."""
    res = _po(r, h, w, shapes, gap=gap)
    if res is None:
        return None
    g, placed = res
    objs = [({(oy + y, ox + x) for y, x in s}, c) for oy, ox, s, c in placed]
    return g, objs


# ----------------------------------------------------------------------------------------------- turtle-program

def _prog(r, k, m, dirs, no_repeat):
    for _ in range(100):
        p = [r.randrange(k) for _ in range(m)]
        if len(set(p)) < k:
            continue
        if any(OPP[dirs[p[i]]] == dirs[p[i + 1]] for i in range(m - 1)):
            continue
        if no_repeat and any(p[i] == p[i + 1] for i in range(m - 1)):
            continue
        return p
    return None


def _walk(steps):
    y = x = 0
    cells = [(0, 0)]
    idx = {(0, 0): 0}
    for d, n in steps:
        dy, dx = DIRS[d]
        for _ in range(n):
            y += dy
            x += dx
            if (y, x) in idx:
                return None
            idx[(y, x)] = len(cells)
            cells.append((y, x))
    for i, (y, x) in enumerate(cells):       # the path must not touch itself
        for dy, dx in DIRS:
            j = idx.get((y + dy, x + dx))
            if j is not None and abs(j - i) != 1:
                return None
    return cells


def _turtle(rng, level, mode):
    k = [2, 3, 4, 4][level]
    if k == 2:
        dirs = [rng.choice([0, 1]), rng.choice([2, 3])]
        rng.shuffle(dirs)
    else:
        dirs = rng.sample(range(4), k)
    cs = colors(rng, k + 3, avoid=(0, GREY))
    dc, P, S, K = cs[:k], cs[k], cs[k + 1], cs[k + 2]
    L0 = 2 if level == 0 else rng.randint(1, 3)

    def make(r):
        m = r.randint(k, k + 1 + level)
        p = _prog(r, k, m, dirs, no_repeat=(mode == "runs"))
        if p is None:
            return None
        if mode == "runs":
            lens = [r.randint(1, 2 + min(level, 2)) for _ in p]
            row0 = [dc[d] for d, n in zip(p, lens) for _ in range(n)]
        elif mode == "key":
            L = r.randint(1, 4)
            lens = [L] * m
            row0 = [dc[d] for d in p]
        else:
            lens = [L0] * m
            row0 = [dc[d] for d in p]
        cells = _walk([(dirs[d], n) for d, n in zip(p, lens)])
        if cells is None:
            return None
        ys = [y for y, x in cells]
        xs = [x for y, x in cells]
        bh, bw = max(ys) - min(ys) + 1, max(xs) - min(xs) + 1
        need_w = len(row0) + (1 + lens[0] if mode == "key" else 0)
        h, w = size_for(r, level, lo=5)
        w = max(w, need_w, bw)
        h = max(h, bh + 2)
        if h > 30 or w > 30:
            return None
        oy = r.randint(2 - min(ys), h - 1 - max(ys))
        ox = r.randint(-min(xs), w - 1 - max(xs))
        g = blank(h, w)
        for x, c in enumerate(row0):
            g[0][x] = c
        if mode == "key":
            for x in range(w - lens[0], w):
                g[0][x] = K
        for x in range(w):
            g[1][x] = GREY
        g[oy][ox] = S
        out = copy(g)
        for y, x in cells[1:]:
            out[oy + y][ox + x] = P
        return g, out
    return _paired(make)


@blind("turtle-program")
def d_turtle_steps(rng, level):
    """Row 0 is a program of single coloured cells (each colour = a fixed direction), row 1 a grey divider. From the
    start pixel, draw a path in a fixed colour: for each command in order (left to right), move a fixed number of
    cells (constant for the task) in that command's direction."""
    return _turtle(rng, level, "steps")


@blind("turtle-program")
def d_turtle_runs(rng, level):
    """Composition (run-length count + direction program): row 0 holds runs of colours; a run of colour c and
    length n means move n cells in c's direction. Draw the path from the start pixel."""
    return _turtle(rng, level, "runs")


@blind("turtle-program")
def d_turtle_key_step(rng, level):
    """Composition (key parameter + program): row 0 holds single-cell direction commands on the left and a bar of a
    key colour at the right end; the bar's length is the step length for every command. Draw the path."""
    return _turtle(rng, level, "key")


# ------------------------------------------------------------------------------------------------- occlusion

def _stack(r, n, h, w, maxs, y0=0):
    """n rectangles drawn in order on rows y0..h-1; consecutive ones overlap and the order is visible."""
    for _ in range(200):
        rects = []
        hh, ww = r.randint(2, maxs), r.randint(2, maxs)
        if hh > h - y0 or ww > w:
            return None
        rects.append((r.randint(y0, h - hh), r.randint(0, w - ww), hh, ww))
        ok = True
        for _i in range(n - 1):
            py, px, ph, pw = rects[-1]
            hh, ww = r.randint(2, maxs), r.randint(2, maxs)
            y = py + r.randint(-hh + 1, ph - 1)
            x = px + r.randint(-ww + 1, pw - 1)
            if y < y0 or x < 0 or y + hh > h or x + ww > w:
                ok = False
                break
            rects.append((y, x, hh, ww))
        if not ok:
            continue
        cols = colors(r, n)
        g = blank(h, w)
        for (y, x, a, b), c in zip(rects, cols):
            for yy in range(y, y + a):
                for xx in range(x, x + b):
                    g[yy][xx] = c
        for i, (y, x, a, b) in enumerate(rects):
            vis = [(yy, xx) for yy in range(y, y + a) for xx in range(x, x + b) if g[yy][xx] == cols[i]]
            if len(vis) < 0.35 * a * b:
                ok = False
                break
            vy = [p[0] for p in vis]
            vx = [p[1] for p in vis]
            if (min(vy), max(vy), min(vx), max(vx)) != (y, y + a - 1, x, x + b - 1):
                ok = False
                break
            for j, (y2, x2, a2, b2) in enumerate(rects):
                if j != i and y2 >= y and x2 >= x and y2 + a2 <= y + a and x2 + b2 <= x + b:
                    ok = False
            if i + 1 < n:
                y2, x2, a2, b2 = rects[i + 1]
                inter = [(yy, xx) for yy in range(max(y, y2), min(y + a, y2 + a2))
                         for xx in range(max(x, x2), min(x + b, x2 + b2))]
                if not any(g[yy][xx] == cols[i + 1] for yy, xx in inter):
                    ok = False
            if not ok:
                break
        if ok:
            return rects, cols, g
    return None


def _draw_rects(g, rects, cols):
    for (y, x, a, b), c in zip(rects, cols):
        for yy in range(y, y + a):
            for xx in range(x, x + b):
                g[yy][xx] = c
    return g


@blind("occlusion")
def d_zorder_column(rng, level):
    """Overlapping filled rectangles of distinct colours. Output a one-column grid listing their colours from the
    topmost (fully visible) rectangle down to the bottom one."""
    def make(r):
        n = r.randint(*[(2, 2), (2, 3), (3, 4), (4, 5)][level])
        h, w = size_for(r, level, lo=7)
        st = _stack(r, n, h, w, [4, 5, 6, 6][level])
        if st is None:
            return None
        rects, cols, g = st
        return g, [[c] for c in reversed(cols)]
    return _paired(make)


@blind("occlusion")
def d_bring_to_front(rng, level):
    """Composition (key + occlusion): the pixel in the top-left corner names a colour; the partly hidden rectangle
    of that colour is brought to the front (redrawn whole on top). Everything else is unchanged."""
    def make(r):
        n = r.randint(*[(2, 2), (2, 3), (3, 4), (3, 5)][level])
        h, w = size_for(r, level, lo=8)
        st = _stack(r, n, h, w, [4, 5, 6, 6][level], y0=2)
        if st is None:
            return None
        rects, cols, g = st
        j = r.randrange(n - 1)
        g[0][0] = cols[j]
        out = copy(g)
        _draw_rects(out, [rects[j]], [cols[j]])
        return g, out
    return _paired(make)


@blind("occlusion")
def d_zorder_reverse(rng, level):
    """Overlapping filled rectangles: reverse their stacking order (the bottom one ends up on top)."""
    def make(r):
        n = r.randint(*[(2, 2), (2, 3), (3, 3), (3, 4)][level])
        h, w = size_for(r, level, lo=7)
        st = _stack(r, n, h, w, [4, 5, 6, 6][level])
        if st is None:
            return None
        rects, cols, g = st
        out = _draw_rects(blank(h, w), rects[::-1], cols[::-1])
        return g, out
    return _paired(make)


# ------------------------------------------------------------------------------------------------ count-layout

@blind("count-layout")
def d_copies_by_dots(rng, level):
    """Composition (count + replicate): each object has a bar of the marker colour along one side; the bar's length
    n says how many extra copies of the object to lay out (one empty cell apart) in a fixed direction. The marker
    bars disappear."""
    M = colors(rng, 1)[0]
    orient = ORIENTS[rng.randrange(8)]
    maxs = [2, 3, 3, 3][level]

    def make(r):
        nobj = r.randint(1, [1, 2, 3, 3][level])
        h, w = size_for(r, level, lo=6)
        items = []
        for _ in range(nobj):
            s = rand_shape(r, maxs, maxs, minc=2)
            sh, sw = shape_hw(s)
            n = r.randint(1, 3)
            c = r.choice([c for c in range(1, 10) if c != M])
            items.append((s, c, n, sh + 1, max(n, (n + 1) * sw + n)))
        res = _po(r, h, w, [(_rect(fh, fw), 1) for s, c, n, fh, fw in items])
        if res is None:
            return None
        g, out = blank(h, w), blank(h, w)
        for (oy, ox, _, _), (s, c, n, fh, fw) in zip(res[1], items):
            sw = shape_hw(s)[1]
            for x in range(n):
                g[oy][ox + x] = M
            for y, x in s:
                g[oy + 1 + y][ox + x] = c
                for k in range(n + 1):
                    out[oy + 1 + y][ox + x + k * (sw + 1)] = c
        return g, out
    return _paired(make, orient)


@blind("count-layout")
def d_count_dims(rng, level):
    """Composition (two counts -> shape): count the objects of colour A (rows) and of colour B (columns); output a
    solid rows x columns rectangle of colour A. Other colours (higher levels) are ignored."""
    A, B, D = colors(rng, 3)
    hi = [3, 4, 4, 5][level]

    def make(r):
        a, b = r.randint(1, hi), r.randint(1, hi)
        nd = r.randint(0, 3) if level >= 2 else 0
        h, w = size_for(r, level, lo=7)
        ms = [2, 2, 3, 3][level]
        shapes = [(rand_shape(r, ms, ms), A) for _ in range(a)] + [(rand_shape(r, ms, ms), B) for _ in range(b)] + \
                 [(rand_shape(r, ms, ms), D) for _ in range(nd)]
        r.shuffle(shapes)
        res = _po(r, h, w, shapes)
        if res is None:
            return None
        return res[0], blank(a, b, A)
    return _paired(make)


@blind("count-layout")
def d_count_indicated_bar(rng, level):
    """Composition (indicator + count + layout): the top-left pixel (set off by a grey L) names a colour; output a
    1 x N row of that colour, where N is the number of objects of that colour."""
    def make(r):
        k = r.randint(2, [2, 3, 4, 4][level])
        cs = colors(r, k, avoid=(0, GREY))
        key = r.choice(cs)
        counts = {c: r.randint(1 if c == key else 0, [3, 4, 5, 6][level]) for c in cs}
        h, w = size_for(r, level, lo=7)
        ms = [2, 2, 3, 3][level]
        shapes = [(rand_shape(r, ms, ms), c) for c in cs for _ in range(counts[c])]
        r.shuffle(shapes)
        res = _po(r, h - 3, w, shapes)
        if res is None:
            return None
        g = blank(h, w)
        _embed(g, res[0], 3, 0)
        g[0][0] = key
        g[0][1] = g[1][0] = g[1][1] = GREY
        return g, [[key] * counts[key]]
    return _paired(make)


@blind("count-layout")
def d_ordinal_pick(rng, level):
    """Composition (count + ordinal + crop): row 0 holds k pixels of the key colour; output the k-th object counting
    from the left (objects occupy separate column ranges), cropped."""
    K = colors(rng, 1)[0]

    def make(r):
        n = r.randint(2, [3, 4, 5, 6][level])
        h, w = size_for(r, level, lo=7)
        ms = [2, 3, 3, 4][level]
        shapes, seen = [], set()
        for _ in range(n):
            for _t in range(20):
                s = _norm(rand_shape(r, ms, ms, minc=2))
                if s not in seen:
                    break
            else:
                return None
            seen.add(s)
            shapes.append((s, r.choice([c for c in range(1, 10) if c != K])))
        total = sum(shape_hw(s)[1] for s, c in shapes) + n - 1
        if total > w:
            w = total + r.randint(0, 2)
        if w > 30 or h < ms + 2:
            return None
        k = r.randint(1, n)
        g = blank(h, w)
        x = r.randint(0, w - total)
        slack = w - total - x
        objs = []
        for s, c in shapes:
            sh, sw = shape_hw(s)
            y = r.randint(2, h - sh)
            cells = {(y + a, x + b) for a, b in s}
            for a, b in cells:
                g[a][b] = c
            objs.append((cells, c))
            x += sw + 1
            if slack:
                e = r.randint(0, slack)
                x += e
                slack -= e
        for i in range(k):
            g[0][i] = K
        return g, _crop(*objs[k - 1])
    return _paired(make)


@blind("count-layout")
def d_bar_difference(rng, level):
    """Composition (compare + subtract): two parallel bars of different colours; output a bar whose length is the
    difference of their lengths, in the colour of the longer bar."""
    orient = rng.choice([_ident, transpose]) if level >= 1 else _ident

    def make(r):
        h, w = size_for(r, level, lo=5)
        a, b = r.randint(1, w), r.randint(1, w)
        if a == b:
            return None
        A, B = colors(r, 2)
        rows = r.sample(range(h), 2)
        if abs(rows[0] - rows[1]) < 2:
            return None
        g = blank(h, w)
        for (row, n, c) in ((rows[0], a, A), (rows[1], b, B)):
            x0 = 0 if level < 2 else r.randint(0, w - n)
            for x in range(x0, x0 + n):
                g[row][x] = c
        return g, [[A if a > b else B] * abs(a - b)]
    return _paired(make, orient)


# ---------------------------------------------------------------------------------------------------- ray-hits

def _rays(rng, level, first):
    G = colors(rng, 1)[0]
    orient = ORIENTS[rng.randrange(8)]

    def make(r):
        h, w = size_for(r, level, lo=7)
        nsrc = r.randint(1, [1, 2, 3, 3][level])
        nobj = r.randint(2, [3, 4, 6, 8][level])
        shapes = [(rand_shape(r, 3, 3, minc=2), G) for _ in range(nobj)]
        res = _place(r, h, w - 2, shapes)
        if res is None:
            return None
        g = blank(h, w)
        objs = [({(y, x + 2) for y, x in cells}, c) for cells, c in res[1]]
        for cells, c in objs:
            for y, x in cells:
                g[y][x] = c
        rows = r.sample(range(h), nsrc)
        scols = colors(r, nsrc, avoid=(0, G))
        out = copy(g)
        owner = {}
        for row, c in zip(rows, scols):
            g[row][0] = c
            out[row][0] = c
            for x in range(1, w):
                if g[row][x] == 0:
                    out[row][x] = c
                    continue
                oi = next(i for i, (cells, _) in enumerate(objs) if (row, x) in cells)
                if owner.get(oi, c) != c:
                    return None
                owner[oi] = c
                if first:
                    break
        if not owner or (level >= 1 and len(owner) == len(objs)):
            return None
        for oi, c in owner.items():
            for y, x in objs[oi][0]:
                out[y][x] = c
        return g, out
    return _paired(make, orient)


@blind("ray-hits")
def d_ray_recolor_hits(rng, level):
    """Composition (ray + select + recolour): each pixel on one edge shoots a straight line across the grid; every
    object the line passes through takes the line's colour."""
    return _rays(rng, level, first=False)


@blind("ray-hits")
def d_ray_first_hit(rng, level):
    """Composition (ray + first contact + recolour): each pixel on one edge shoots a line that stops at the first
    object in its path; that object takes the line's colour, objects further along are unchanged."""
    return _rays(rng, level, first=True)


@blind("ray-hits")
def d_key_ray_length(rng, level):
    """Composition (key parameter + rays): a bar of the key colour at the top-left has length n; every marker pixel
    grows a line of n more cells in one fixed direction, in its own colour."""
    K = colors(rng, 1)[0]
    d = rng.randrange(4)
    mcols = colors(rng, 2, avoid=(0, K))

    def make(r):
        h, w = size_for(r, level, lo=7)
        n = r.randint(1, min(5, w - 1))
        m = r.randint(1, [2, 3, 4, 5][level])
        g = blank(h, w)
        for x in range(n):
            g[0][x] = K
        out = copy(g)
        used = set()
        dy, dx = DIRS[d]
        for _ in range(m):
            for _t in range(30):
                y, x = r.randint(2, h - 1), r.randint(0, w - 1)
                cells = [(y + dy * i, x + dx * i) for i in range(n + 1)]
                if all(2 <= a < h and 0 <= b < w for a, b in cells):
                    halo = {(a + p, b + q) for a, b in cells for p in (-1, 0, 1) for q in (-1, 0, 1)}
                    if not (halo & used):
                        break
            else:
                return None
            used |= set(cells)
            c = r.choice(mcols[:1 + (level >= 2)])
            g[y][x] = c
            for a, b in cells:
                out[a][b] = c
        return g, out
    return _paired(make)


# -------------------------------------------------------------------------------------------------- projections

@blind("projections")
def d_row_col_intersections(rng, level):
    """Pixels of colour A mark rows and pixels of colour B mark columns; every empty cell where a marked row
    crosses a marked column becomes colour C."""
    A, B, C = colors(rng, 3)

    def make(r):
        h, w = size_for(r, level, lo=6)
        na = r.randint(1, [2, 3, 3, 4][level])
        nb = r.randint(1, [2, 3, 3, 4][level])
        if na * nb < 2 or na + nb > min(h, w):
            return None
        ra = r.sample(range(h), na)
        cb = r.sample(range(w), nb)
        rb = r.sample([y for y in range(h) if y not in ra], nb)
        ca = r.sample([x for x in range(w) if x not in cb], na)
        g = blank(h, w)
        for y, x in zip(ra, ca):
            g[y][x] = A
        for y, x in zip(rb, cb):
            g[y][x] = B
        out = copy(g)
        for y in ra:
            for x in cb:
                out[y][x] = C
        return g, out
    return _paired(make)


@blind("projections")
def d_shadow_on_wall(rng, level):
    """A full-length wall runs along one edge; each object casts its colour onto the wall cells facing it (the
    wall segment covering the object's span)."""
    W = colors(rng, 1)[0]
    orient = ORIENTS[rng.randrange(8)]

    def make(r):
        h, w = size_for(r, level, lo=7)
        n = r.randint(1, [2, 3, 4, 5][level])
        ms = [2, 3, 3, 4][level]
        objs, x = [], r.randint(0, 1)
        for _ in range(n):
            s = rand_shape(r, ms, ms)
            sh, sw = shape_hw(s)
            if x + sw > w or sh > h - 3:
                break
            objs.append((s, x, r.choice([c for c in range(1, 10) if c != W])))
            x += sw + r.randint(1, 3)
        if not objs:
            return None
        g = blank(h, w)
        for x in range(w):
            g[h - 1][x] = W
        out_cols = {}
        for s, x0, c in objs:
            sh, sw = shape_hw(s)
            y0 = r.randint(0, h - 2 - sh)
            for y, x in s:
                g[y0 + y][x0 + x] = c
            for x in range(x0, x0 + sw):
                out_cols[x] = c
        out = copy(g)
        for x, c in out_cols.items():
            out[h - 1][x] = c
        return g, out
    return _paired(make, orient)


# -------------------------------------------------------------------------------------------------- empty-space

@blind("empty-space")
def d_empty_lines(rng, level):
    """Rows with no pixels are filled with colour A, columns with no pixels with colour B, and cells where an empty
    row meets an empty column get colour C."""
    A, B, C = colors(rng, 3)

    def make(r):
        h, w = size_for(r, level, lo=6)
        er = set(r.sample(range(h), r.randint(1, max(1, h // 4))))
        ec = set(r.sample(range(w), r.randint(1, max(1, w // 4))))
        noise = colors(r, r.randint(1, 3), avoid=(0, A, B, C))
        g = blank(h, w)
        free = [(y, x) for y in range(h) for x in range(w) if y not in er and x not in ec]
        for y, x in free:
            if r.random() < 0.3:
                g[y][x] = r.choice(noise)
        if any(y not in er and not any(g[y]) for y in range(h)):
            return None
        if any(x not in ec and not any(g[y][x] for y in range(h)) for x in range(w)):
            return None
        out = copy(g)
        for y in er:
            for x in range(w):
                out[y][x] = A
        for x in ec:
            for y in range(h):
                out[y][x] = C if y in er else B
        return g, out
    return _paired(make)


@blind("empty-space")
def d_largest_empty_square(rng, level):
    """Scattered pixels; the single largest square area containing no pixels is filled with colour K."""
    K = colors(rng, 1)[0]

    def make(r):
        h, w = size_for(r, level, lo=6)
        noise = colors(r, r.randint(1, 2), avoid=(0, K))
        p = r.uniform(0.3, 0.45)
        g = [[r.choice(noise) if r.random() < p else 0 for _ in range(w)] for _ in range(h)]
        dp = [[0] * (w + 1) for _ in range(h + 1)]
        best, where = 0, []
        for y in range(h):
            for x in range(w):
                if g[y][x] == 0:
                    v = 1 + min(dp[y][x + 1], dp[y + 1][x], dp[y][x])
                    dp[y + 1][x + 1] = v
                    if v > best:
                        best, where = v, [(y, x)]
                    elif v == best:
                        where.append((y, x))
        if best < 2 or len(where) != 1:
            return None
        y1, x1 = where[0]
        out = copy(g)
        for y in range(y1 - best + 1, y1 + 1):
            for x in range(x1 - best + 1, x1 + 1):
                out[y][x] = K
        return g, out
    return _paired(make, tries=60)


# -------------------------------------------------------------------------------------------------------- wires

@blind("wires")
def d_wire_inherit(rng, level):
    """Composition (connectivity + recolour [+ delete]): grey boxes; some are joined to the grid edge by a straight
    coloured wire. A wired box takes its wire's colour. Unwired boxes either stay grey or are removed (fixed per
    task)."""
    delete = level >= 1 and rng.random() < 0.5
    orient = ORIENTS[rng.randrange(8)]

    def make(r):
        h, w = size_for(r, level, lo=7)
        nb = r.randint(2, [3, 4, 5, 6][level])
        shapes = [(_rect(r.randint(2, 3), r.randint(2, 3)), GREY) for _ in range(nb)]
        res = _place(r, h, w - 3, shapes)
        if res is None:
            return None
        boxes = [{(y, x + 3) for y, x in cells} for cells, c in res[1]]
        g = blank(h, w)
        allbox = set().union(*boxes)
        for y, x in allbox:
            g[y][x] = GREY
        nw = r.randint(1, nb - 1)
        wired = r.sample(range(nb), nw)
        wcols = colors(r, nw, avoid=(0, GREY))
        out = copy(g)
        used_rows = set()
        for bi, c in zip(wired, wcols):
            ys = sorted({y for y, x in boxes[bi]})
            x0 = min(x for y, x in boxes[bi])
            rs = [y for y in ys if not ({y - 1, y, y + 1} & used_rows)]
            r.shuffle(rs)
            for y in rs:
                path = [(y, x) for x in range(x0)]
                near = {(a + p, b) for a, b in path for p in (-1, 0, 1)}
                if not (near & allbox):
                    break
            else:
                return None
            used_rows.add(y)
            for a, b in path:
                g[a][b] = c
                out[a][b] = c
            for a, b in boxes[bi]:
                out[a][b] = c
        if delete:
            for bi in range(nb):
                if bi not in wired:
                    for a, b in boxes[bi]:
                        out[a][b] = 0
        return g, out
    return _paired(make, orient)


@blind("wires")
def d_nearest_anchor_color(rng, level):
    """Single coloured anchor pixels and grey shapes: each grey shape takes the colour of the anchor nearest to it."""
    def make(r):
        h, w = size_for(r, level, lo=7)
        na = r.randint(2, [2, 3, 3, 4][level])
        nobj = r.randint(2, [3, 4, 6, 7][level])
        acols = colors(r, na, avoid=(0, GREY))
        shapes = [({(0, 0)}, c) for c in acols] + [(rand_shape(r, 3, 3, minc=2), GREY) for _ in range(nobj)]
        res = _place(r, h, w, shapes)
        if res is None:
            return None
        g, objs = res
        anchors = [(next(iter(cells)), c) for cells, c in objs[:na]]
        out = copy(g)
        for cells, _ in objs[na:]:
            ds = sorted((min(abs(y - ay) + abs(x - ax) for y, x in cells), c) for (ay, ax), c in anchors)
            if ds[1][0] - ds[0][0] < 2:
                return None
            for y, x in cells:
                out[y][x] = ds[0][1]
        return g, out
    return _paired(make)


# ------------------------------------------------------------------------------------------------- grid-legend

@blind("grid-legend")
def d_legend_lengths(rng, level):
    """Composition (legend lookup + extension): a legend left of a grey divider shows one bar per colour; each pixel
    of that colour in the main area becomes a line of the same length as its legend bar, growing in a fixed
    direction."""
    Lw = 5
    orient = rng.choice([_ident, fliplr, flipud, _r180])

    def make(r):
        k = r.randint(1 if level == 0 else 2, [2, 3, 3, 4][level])
        h, w = size_for(r, level, lo=8)
        h = max(h, 2 * k + 1)
        w = max(w, Lw + 5)
        cs = colors(r, k, avoid=(0, GREY))
        lens = [r.randint(2, Lw) for _ in range(k)]
        g = blank(h, w)
        for y in range(h):
            g[y][Lw] = GREY
        for i, (c, n) in enumerate(zip(cs, lens)):
            for x in range(n):
                g[2 * i][x] = c
        out = copy(g)
        used = set()
        for c, n in zip(cs, lens):
            for _ in range(r.randint(1, 1 + (level >= 2))):
                for _t in range(30):
                    y, x = r.randint(0, h - n), r.randint(Lw + 2, w - 1)
                    cells = [(y + i, x) for i in range(n)]
                    halo = {(a + p, b + q) for a, b in cells for p in (-1, 0, 1) for q in (-1, 0, 1)}
                    if not (halo & used):
                        break
                else:
                    return None
                used |= set(cells)
                g[y][x] = c
                for a, b in cells:
                    out[a][b] = c
        return g, out
    return _paired(make, orient)


@blind("grid-legend")
def d_sequence_paint(rng, level):
    """Composition (legend sequence + ordering): row 0 lists colours left to right above a grey divider; the grey
    objects below, taken from left to right, are painted with those colours in order."""
    def make(r):
        k = r.randint(2, [3, 4, 5, 6][level])
        h, w = size_for(r, level, lo=7)
        ms = [2, 3, 3, 3][level]
        shapes = [rand_shape(r, ms, ms) for _ in range(k)]
        total = sum(shape_hw(s)[1] for s in shapes) + k - 1
        w = max(w, total, k)
        if w > 30:
            return None
        cs = colors(r, k, avoid=(0, GREY))
        g = blank(h, w)
        for i, c in enumerate(cs):
            g[0][i] = c
        for x in range(w):
            g[1][x] = GREY
        out = copy(g)
        x = r.randint(0, w - total)
        slack = w - total - x
        for s, c in zip(shapes, cs):
            sh, sw = shape_hw(s)
            if sh > h - 3:
                return None
            y = r.randint(3, h - sh)
            for a, b in s:
                g[y + a][x + b] = GREY
                out[y + a][x + b] = c
            x += sw + 1
            if slack:
                e = r.randint(0, slack)
                x += e
                slack -= e
        return g, out
    return _paired(make)


@blind("grid-legend")
def d_zone_recolor(rng, level):
    """Composition (zones + recolour + delete): the top row is split into coloured bands; each grey object below
    that lies entirely under one band takes that band's colour; objects spanning two bands are removed."""
    orient = rng.choice([_ident, _r180, rot90, _r270])

    def make(r):
        h, w = size_for(r, level, lo=8)
        nb = r.randint(2, [2, 3, 4, 4][level])
        if w < 3 * nb:
            return None
        cuts = sorted(r.sample(range(3, w - 2), nb - 1)) if nb > 1 else []
        if any(b - a < 3 for a, b in zip([0] + cuts, cuts + [w])):
            return None
        bands = list(zip([0] + cuts, cuts + [w]))
        cs = colors(r, nb, avoid=(0, GREY))
        nobj = r.randint(2, [3, 4, 6, 7][level])
        shapes = [(rand_shape(r, 3, 3), GREY) for _ in range(nobj)]
        res = _place(r, h - 2, w, shapes)
        if res is None:
            return None
        g = blank(h, w)
        for (a, b), c in zip(bands, cs):
            for x in range(a, b):
                g[0][x] = c
        out = copy(g)
        straddle = 0
        for cells, _ in res[1]:
            xs = {x for y, x in cells}
            zone = [c for (a, b), c in zip(bands, cs) if a <= min(xs) and max(xs) < b]
            for y, x in cells:
                g[y + 2][x] = GREY
                out[y + 2][x] = zone[0] if zone else 0
            straddle += not zone
        if level == 0 and straddle:
            return None
        return g, out
    return _paired(make, orient)


# ---------------------------------------------------------------------------------------------- context-switch

@blind("context-switch")
def d_indicator_line_axis(rng, level):
    """Composition (indicator selects rule + lines): a 2x2 block in the top-left corner is one of two colours; one
    colour means every marker pixel extends into a full horizontal line, the other a full vertical line (lines
    only cover empty cells)."""
    A, B = colors(rng, 2)
    mc = colors(rng, 4, avoid=(0, A, B))
    state = [rng.randrange(2)]

    def make(r):
        horiz = state[0] % 2 == 0
        h, w = size_for(r, level, lo=7)
        m = r.randint(1, [2, 3, 4, 4][level])
        if m > min(h, w) - 3:
            return None
        ys = r.sample(range(3, h), m)
        xs = r.sample(range(3, w), m)
        g = blank(h, w)
        for y in (0, 1):
            for x in (0, 1):
                g[y][x] = A if horiz else B
        cs = [r.choice(mc[:1 + level]) for _ in range(m)]
        for y, x, c in zip(ys, xs, cs):
            g[y][x] = c
        out = copy(g)
        for y, x, c in zip(ys, xs, cs):
            cells = [(y, q) for q in range(w)] if horiz else [(p, x) for p in range(h)]
            for a, b in cells:
                if out[a][b] == 0:
                    out[a][b] = c
        state[0] += 1
        return g, out
    return _paired(make)


@blind("context-switch")
def d_indicator_two_rules(rng, level):
    """Composition (indicator selects rule): a 2x2 block in the top-left corner is colour A or colour B. With A,
    every solid rectangle is hollowed out (only its border stays); with B, every rectangle gets a one-cell frame
    of colour B around it."""
    A, B = colors(rng, 2)
    state = [rng.randrange(2)]

    def make(r):
        mode = state[0] % 2
        h, w = size_for(r, level, lo=9)
        n = r.randint(1, [2, 3, 4, 5][level])
        shapes = [(_rect(r.randint(3, 5), r.randint(3, 5)), r.choice([c for c in range(1, 10) if c not in (A, B)]))
                  for _ in range(n)]
        res = _place(r, h - 4, w - 2, shapes, gap=2)
        if res is None:
            return None
        g = blank(h, w)
        for y in (0, 1):
            for x in (0, 1):
                g[y][x] = B if mode else A
        out = copy(g)
        for cells, c in res[1]:
            cells = {(y + 3, x + 1) for y, x in cells}
            ys = [y for y, x in cells]
            xs = [x for y, x in cells]
            y0, y1, x0, x1 = min(ys), max(ys), min(xs), max(xs)
            for y, x in cells:
                g[y][x] = c
                out[y][x] = c
                if not mode and y0 < y < y1 and x0 < x < x1:
                    out[y][x] = 0
            if mode:
                for y in range(y0 - 1, y1 + 2):
                    for x in range(x0 - 1, x1 + 2):
                        if (y, x) not in cells:
                            out[y][x] = B
        state[0] += 1
        return g, out
    return _paired(make)


# ------------------------------------------------------------------------------------------------- shape-stats

@blind("shape-stats")
def d_most_frequent_shape(rng, level):
    """Composition (group by shape + count + crop): all objects share one colour; output the shape that occurs most
    often, cropped."""
    def make(r):
        f = r.randint(2, [2, 3, 3, 4][level])
        nd = r.randint(1, [2, 3, 4, 4][level])
        ms = [2, 3, 3, 3][level]
        main = _norm(rand_shape(r, ms, ms, minc=2))
        fams = [_d8(main)]
        types = [(main, f)]
        for _ in range(nd):
            for _t in range(30):
                s = _norm(rand_shape(r, ms, ms, minc=2))
                if not any(s in fm for fm in fams):
                    break
            else:
                return None
            fams.append(_d8(s))
            types.append((s, r.randint(1, f - 1)))
        c = r.randint(1, 9)
        shapes = [(s, c) for s, k in types for _ in range(k)]
        r.shuffle(shapes)
        h, w = size_for(r, level, lo=8)
        res = _po(r, h, w, shapes)
        if res is None:
            return None
        return res[0], _crop(main, c)
    return _paired(make)


@blind("shape-stats")
def d_most_attached(rng, level):
    """Composition (count attachments + select + crop): coloured rectangles have grey dots stuck to their outside;
    output the rectangle with the most dots attached, cropped, without the dots."""
    def make(r):
        n = r.randint(2, [2, 3, 4, 5][level])
        h, w = size_for(r, level, lo=9)
        cs = colors(r, n, avoid=(0, GREY))
        shapes = [(_rect(r.randint(2, 4), r.randint(2, 4)), c) for c in cs]
        res = _place(r, h - 2, w - 2, shapes, gap=3)
        if res is None:
            return None
        counts = r.sample(range(0, 6), n)
        g = blank(h, w)
        best = max(range(n), key=lambda i: counts[i])
        for (cells, c), k in zip(res[1], counts):
            cells = {(y + 1, x + 1) for y, x in cells}
            for y, x in cells:
                g[y][x] = c
            ring = sorted({(y + dy, x + dx) for y, x in cells for dy, dx in DIRS} - cells)
            r.shuffle(ring)
            chosen = []
            for p in ring:
                if len(chosen) == k:
                    break
                if all(abs(p[0] - q[0]) + abs(p[1] - q[1]) > 1 for q in chosen):
                    chosen.append(p)
            if len(chosen) < k:
                return None
            for y, x in chosen:
                g[y][x] = GREY
        return g, _crop(res[1][best][0], res[1][best][1])
    return _paired(make)


@blind("shape-stats")
def d_size_match_key(rng, level):
    """Composition (count key + select by size + recolour): row 0 holds n pixels of the key colour; the object made
    of exactly n cells is recoloured to the key colour."""
    K = colors(rng, 1)[0]

    def make(r):
        nobj = r.randint(2, [3, 4, 5, 6][level])
        sizes = r.sample(range(1, [5, 7, 8, 9][level] + 1), nobj)
        n = r.choice(sizes)
        h, w = size_for(r, level, lo=7)
        if n > w:
            return None
        shapes = []
        for sz in sizes:
            for _t in range(30):
                s = rand_shape(r, 3, 4, minc=sz)
                if len(s) == sz:
                    break
            else:
                return None
            shapes.append((s, r.choice([c for c in range(1, 10) if c != K])))
        res = _place(r, h - 2, w, shapes)
        if res is None:
            return None
        g = blank(h, w)
        for x in range(n):
            g[0][x] = K
        out = copy(g)
        for cells, c in res[1]:
            for y, x in cells:
                g[y + 2][x] = c
                out[y + 2][x] = K if len(cells) == n else c
        return g, out
    return _paired(make)


# ---------------------------------------------------------------------------------------------- geometry-marks

@blind("geometry-marks")
def d_center_marks(rng, level):
    """Solid rectangles that have a single centre cell (odd height and odd width) get that cell marked with colour
    K; rectangles without a centre cell are unchanged."""
    K = colors(rng, 1)[0]

    def make(r):
        n = r.randint(1, [2, 3, 4, 5][level])
        h, w = size_for(r, level, lo=7)
        dims = [3, 5] if level < 2 else [2, 3, 4, 5, 6]
        shapes = [(_rect(r.choice(dims), r.choice(dims)), r.choice([c for c in range(1, 10) if c != K]))
                  for _ in range(n)]
        res = _place(r, h, w, shapes)
        if res is None:
            return None
        g, objs = res
        out = copy(g)
        for cells, c in objs:
            ys = [y for y, x in cells]
            xs = [x for y, x in cells]
            if (max(ys) - min(ys)) % 2 == 0 and (max(xs) - min(xs)) % 2 == 0:
                out[(max(ys) + min(ys)) // 2][(max(xs) + min(xs)) // 2] = K
        if out == g:
            return None
        return g, out
    return _paired(make)


@blind("geometry-marks")
def d_rect_overlap(rng, level):
    """Pairs of overlapping filled rectangles: the cells covered by both rectangles of a pair become colour C."""
    C = colors(rng, 1)[0]

    def make(r):
        npair = 1 if level < 2 else r.randint(1, 2)
        h, w = size_for(r, level, lo=8)
        g = blank(h, w)
        out = blank(h, w)
        parts = [(0, w)] if npair == 1 else [(0, w // 2), (w // 2 + 1, w)]
        for a, b in parts:
            sub_w = b - a
            for _t in range(40):
                st = _stack(r, 2, h, sub_w, [4, 5, 6, 6][level])
                if st is None:
                    return None
                rects, cols, sg = st
                if C in cols:
                    continue
                (y1, x1, h1, w1), (y2, x2, h2, w2) = rects
                iy0, iy1 = max(y1, y2), min(y1 + h1, y2 + h2)
                ix0, ix1 = max(x1, x2), min(x1 + w1, x2 + w2)
                if (iy1 - iy0) * (ix1 - ix0) not in (h1 * w1, h2 * w2):
                    break
            else:
                return None
            for y in range(h):
                for x in range(sub_w):
                    g[y][a + x] = sg[y][x]
                    out[y][a + x] = sg[y][x]
            for y in range(iy0, iy1):
                for x in range(ix0, ix1):
                    out[y][a + x] = C
        return g, out
    return _paired(make)


@blind("geometry-marks")
def d_checker_objects(rng, level):
    """Each solid rectangle is turned into a checkerboard: starting from its top-left cell (which keeps its colour),
    every other cell becomes colour K."""
    K = colors(rng, 1)[0]

    def make(r):
        n = r.randint(1, [2, 3, 4, 5][level])
        h, w = size_for(r, level, lo=6)
        shapes = [(_rect(r.randint(2, 5), r.randint(2, 5)), r.choice([c for c in range(1, 10) if c != K]))
                  for _ in range(n)]
        res = _place(r, h, w, shapes)
        if res is None:
            return None
        g, objs = res
        out = copy(g)
        for cells, c in objs:
            y0 = min(y for y, x in cells)
            x0 = min(x for y, x in cells)
            for y, x in cells:
                if (y - y0 + x - x0) % 2:
                    out[y][x] = K
        return g, out
    return _paired(make)
