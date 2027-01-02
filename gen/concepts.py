"""Procedural ARC-like task generators.

Each generator is a function gen(rng, level) -> (sampler, rule, meta) or None, where sampler(rng)
returns an input grid (list of lists) and rule(grid) returns the output grid (or None if the rule does not
apply). A task is made by drawing the parameters once, then 3-4 demonstration pairs and 1 test pair.

`level` (0-3) controls grid size, number of objects, distractors and noise. Families group generators by
concept so whole families can be held out. Chains compose 2-4 same-shape rules.

Everything is deterministic given the random generator, so a task is stored as (generator, level, seed).
"""
import random

FAMILIES = {}   # family -> list of generator names
GENS = {}       # name -> (family, fn)


def gen(family):
    def deco(fn):
        GENS[fn.__name__] = (family, fn)
        FAMILIES.setdefault(family, []).append(fn.__name__)
        return fn
    return deco


# ---------------------------------------------------------------- helpers

def blank(h, w, c=0):
    return [[c] * w for _ in range(h)]


def copy(g):
    return [r[:] for r in g]


def size_for(rng, level, lo=4):
    hi = [8, 12, 18, 26][level]
    lo = max(lo, [3, 5, 8, 10][level])
    hi = max(hi, lo + 2)
    return rng.randint(lo, hi), rng.randint(lo, hi)


def colors(rng, k, avoid=(0,)):
    cs = [c for c in range(10) if c not in avoid]
    rng.shuffle(cs)
    return cs[:k]


def rand_shape(rng, maxh, maxw, minc=1):
    """A random 4-connected blob inside a maxh x maxw box, as a set of (y, x)."""
    h, w = rng.randint(1, maxh), rng.randint(1, maxw)
    n = rng.randint(max(minc, 1), max(minc, h * w))
    pts = {(rng.randrange(h), rng.randrange(w))}
    tries = 0
    while len(pts) < n and tries < 200:
        tries += 1
        y, x = rng.choice(sorted(pts))
        dy, dx = rng.choice([(0, 1), (1, 0), (0, -1), (-1, 0)])
        if 0 <= y + dy < h and 0 <= x + dx < w:
            pts.add((y + dy, x + dx))
    y0 = min(y for y, x in pts)
    x0 = min(x for y, x in pts)
    return {(y - y0, x - x0) for y, x in pts}


def shape_hw(s):
    return max(y for y, x in s) + 1, max(x for y, x in s) + 1


def place_objects(rng, h, w, shapes, bg=0, gap=1, tries=300):
    """Place (shape, colour) pairs without touching (gap cells apart). Returns grid and placements."""
    g = blank(h, w, bg)
    occ = set()
    placed = []
    for s, c in shapes:
        sh, sw = shape_hw(s)
        if sh > h or sw > w:
            return None
        for _ in range(tries):
            oy, ox = rng.randint(0, h - sh), rng.randint(0, w - sw)
            cells = {(oy + y, ox + x) for y, x in s}
            halo = {(y + a, x + b) for y, x in cells for a in range(-gap, gap + 1) for b in range(-gap, gap + 1)}
            if not (halo & occ):
                for y, x in cells:
                    g[y][x] = c if not callable(c) else c(y - oy, x - ox)
                occ |= cells
                placed.append((oy, ox, s, c))
                break
        else:
            return None
    return g, placed


def components(g, bg=0, diag=False):
    h, w = len(g), len(g[0])
    seen = [[False] * w for _ in range(h)]
    out = []
    nb = [(-1, 0), (1, 0), (0, -1), (0, 1)] + ([(-1, -1), (-1, 1), (1, -1), (1, 1)] if diag else [])
    for y in range(h):
        for x in range(w):
            if seen[y][x] or g[y][x] == bg:
                continue
            c = g[y][x]
            st, pts = [(y, x)], []
            seen[y][x] = True
            while st:
                a, b = st.pop()
                pts.append((a, b))
                for dy, dx in nb:
                    p, q = a + dy, b + dx
                    if 0 <= p < h and 0 <= q < w and not seen[p][q] and g[p][q] == c:
                        seen[p][q] = True
                        st.append((p, q))
            out.append((c, pts))
    return out


def add_noise(rng, g, p, cols, bg=0):
    for y in range(len(g)):
        for x in range(len(g[0])):
            if g[y][x] == bg and rng.random() < p:
                g[y][x] = rng.choice(cols)
    return g


def rot90(g):
    return [list(r) for r in zip(*g[::-1])]


def fliplr(g):
    return [r[::-1] for r in g]


def flipud(g):
    return [r[:] for r in g[::-1]]


def transpose(g):
    return [list(r) for r in zip(*g)]


def sparse_input(rng, level, ncol=None, density=None, bg=0):
    h, w = size_for(rng, level)
    cs = colors(rng, ncol or rng.randint(1, 4), avoid=(bg,))
    d = density or rng.uniform(0.1, 0.4)

    def s(r):
        g = blank(h, w, bg)
        for y in range(h):
            for x in range(w):
                if r.random() < d:
                    g[y][x] = r.choice(cs)
        return g
    return s, cs


def objects_input(rng, level, nobj=None, maxs=None, ncol=None, bg=0, same_color=None, fixed_size=False):
    """A sampler for grids with several random objects (each one colour)."""
    h0, w0 = size_for(rng, level, lo=6)
    cs = colors(rng, ncol or rng.randint(1, 4), avoid=(bg,))
    ms = maxs or [3, 3, 4, 5][level]
    fixed = (rng.randint(h0, h0), rng.randint(w0, w0)) if fixed_size else None

    def s(r):
        h, w = fixed or size_for(r, level, lo=6)
        n = nobj or r.randint(2, [3, 4, 6, 8][level])
        shapes = [(rand_shape(r, ms, ms), same_color if same_color is not None else r.choice(cs)) for _ in range(n)]
        res = place_objects(r, h, w, shapes, bg)
        return None if res is None else res[0]
    return s, cs


# ---------------------------------------------------------------- geometry

@gen("geometry")
def g_dihedral(rng, level):
    k = rng.randint(1, 7)
    fs = [lambda g: g, rot90, lambda g: rot90(rot90(g)), lambda g: rot90(rot90(rot90(g))), fliplr, flipud, transpose,
          lambda g: rot90(rot90(transpose(g)))]
    s, _ = sparse_input(rng, level)
    return s, fs[k], {"k": k}


@gen("geometry")
def g_crop_content(rng, level):
    def s(r):
        h, w = size_for(r, level, lo=6)
        g = blank(h, w)
        sh, sw = r.randint(2, max(2, h // 2)), r.randint(2, max(2, w // 2))
        oy, ox = r.randint(0, h - sh), r.randint(0, w - sw)
        cs = colors(r, r.randint(1, 3))
        for y in range(sh):
            for x in range(sw):
                if r.random() < 0.7:
                    g[oy + y][ox + x] = r.choice(cs)
        g[oy][ox] = g[oy + sh - 1][ox + sw - 1] = cs[0]
        return g

    def rule(g):
        ys = [y for y, r in enumerate(g) if any(r)]
        xs = [x for x in range(len(g[0])) if any(r[x] for r in g)]
        return [r[min(xs):max(xs) + 1] for r in g[min(ys):max(ys) + 1]]
    return s, rule, {}


@gen("geometry")
def g_scale(rng, level):
    k = rng.randint(2, 3)

    def s(r):
        h, w = r.randint(2, [3, 4, 6, 9][level]), r.randint(2, [3, 4, 6, 9][level])
        return [[r.choice([0] + colors(r, 3)) for _ in range(w)] for _ in range(h)]

    def rule(g):
        return [[v for v in row for _ in range(k)] for row in g for _ in range(k)]
    return s, rule, {"k": k}


@gen("tiling")
def g_tile(rng, level):
    a, b = rng.randint(1, 3), rng.randint(1, 3)
    if a * b == 1:
        b = 2
    mode = rng.choice(["plain", "mirror"])

    def s(r):
        h, w = r.randint(2, [3, 4, 5, 8][level]), r.randint(2, [3, 4, 5, 8][level])
        return [[r.choice([0] + colors(r, 3)) for _ in range(w)] for _ in range(h)]

    def rule(g):
        rows = []
        for i in range(a):
            blk = g if (mode == "plain" or i % 2 == 0) else flipud(g)
            for row in blk:
                out = []
                for j in range(b):
                    out += row if (mode == "plain" or j % 2 == 0) else row[::-1]
                rows.append(out)
        return rows
    return s, rule, {"a": a, "b": b, "mode": mode}


@gen("tiling")
def g_fractal(rng, level):
    inv = rng.random() < 0.3

    def s(r):
        n = 3 if level < 2 else r.choice([3, 4])
        c = r.choice(range(1, 10))
        return [[c if r.random() < 0.5 else 0 for _ in range(n)] for _ in range(n)]

    def rule(g):
        n = len(g)
        out = blank(n * n, n * n)
        for y in range(n):
            for x in range(n):
                if (g[y][x] != 0) != inv:
                    for a in range(n):
                        for b in range(n):
                            out[y * n + a][x * n + b] = g[a][b]
        return out
    return s, rule, {"inv": inv}


# ---------------------------------------------------------------- objects

@gen("objects")
def g_recolor_by_size_rank(rng, level):
    big, small = colors(rng, 2)
    which = rng.choice(["largest", "smallest"])
    s, cs = objects_input(rng, level, ncol=1)

    def rule(g):
        comps = components(g, 0, True)
        sizes = sorted(len(p) for c, p in comps)
        if len(comps) < 2 or sizes[0] == sizes[1] or sizes[-1] == sizes[-2]:
            return None
        out = copy(g)
        tgt = sizes[-1] if which == "largest" else sizes[0]
        for c, p in comps:
            if len(p) == tgt:
                for y, x in p:
                    out[y][x] = big
        return out
    return s, rule, {}


@gen("objects")
def g_recolor_by_size(rng, level):
    """Objects of size n get colour m[n] (a count-dependent rule)."""
    pal = colors(rng, 4)
    s, cs = objects_input(rng, level, ncol=1, maxs=2)

    def rule(g):
        out = copy(g)
        for c, p in components(g, 0, False):
            if len(p) > 4:
                return None
            for y, x in p:
                out[y][x] = pal[len(p) - 1]
        return out
    return s, rule, {}


@gen("objects")
def g_delete_small(rng, level):
    k = rng.randint(1, 3)
    s, cs = objects_input(rng, level)

    def rule(g):
        out = copy(g)
        comps = components(g, 0, True)
        if all(len(p) > k for c, p in comps) or all(len(p) <= k for c, p in comps):
            return None
        for c, p in comps:
            if len(p) <= k:
                for y, x in p:
                    out[y][x] = 0
        return out
    return s, rule, {"k": k}


@gen("objects")
def g_crop_largest(rng, level):
    which = rng.choice(["largest", "smallest", "unique_color"])
    s, cs = objects_input(rng, level, ncol=3 if which == "unique_color" else None)

    def rule(g):
        comps = components(g, 0, True)
        if len(comps) < 2:
            return None
        if which == "unique_color":
            from collections import Counter
            cc = Counter(c for c, p in comps)
            pick = [p for c, p in comps if cc[c] == 1]
            if len(pick) != 1:
                return None
            p = pick[0]
        else:
            sizes = sorted(len(p) for c, p in comps)
            t = sizes[-1] if which == "largest" else sizes[0]
            if sizes.count(t) != 1:
                return None
            p = [p for c, p in comps if len(p) == t][0]
        y0, y1 = min(y for y, x in p), max(y for y, x in p)
        x0, x1 = min(x for y, x in p), max(x for y, x in p)
        return [r[x0:x1 + 1] for r in g[y0:y1 + 1]]
    return s, rule, {}


@gen("objects")
def g_border_objects(rng, level):
    c_new = colors(rng, 1)[0]
    mode = rng.choice(["recolor", "delete"])
    s, cs = objects_input(rng, level, ncol=1)

    def rule(g):
        h, w = len(g), len(g[0])
        out = copy(g)
        hit = miss = 0
        for c, p in components(g, 0, True):
            if any(y in (0, h - 1) or x in (0, w - 1) for y, x in p):
                hit += 1
                for y, x in p:
                    out[y][x] = c_new if mode == "recolor" else 0
            else:
                miss += 1
        return out if hit and miss else None
    return s, rule, {}


@gen("objects")
def g_holes_recolor(rng, level):
    c_new = colors(rng, 1)[0]

    def s(r):
        h, w = size_for(r, level, lo=8)
        shapes = []
        for _ in range(r.randint(2, [3, 4, 5, 7][level])):
            a, b = r.randint(3, 4), r.randint(3, 4)
            ring = {(y, x) for y in range(a) for x in range(b) if y in (0, a - 1) or x in (0, b - 1)}
            shapes.append((ring if r.random() < 0.5 else {(y, x) for y in range(a) for x in range(b)}, 5))
        res = place_objects(r, h, w, shapes)
        return None if res is None else res[0]

    def rule(g):
        out = copy(g)
        comps = components(g, 0, False)
        k = 0
        for c, p in comps:
            ps = set(p)
            y0, y1 = min(y for y, x in p), max(y for y, x in p)
            x0, x1 = min(x for y, x in p), max(x for y, x in p)
            if any((y, x) not in ps for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)):
                k += 1
                for y, x in p:
                    out[y][x] = c_new
        return out if 0 < k < len(comps) else None
    return s, rule, {}


# ---------------------------------------------------------------- gravity

@gen("gravity")
def g_gravity_cells(rng, level):
    d = rng.randint(0, 3)
    s, cs = sparse_input(rng, level, density=rng.uniform(0.1, 0.3))

    def rule(g):
        t = g
        for _ in range(d):
            t = rot90(t)
        out = []
        for row in transpose(t):
            vals = [v for v in row if v]
            out.append([0] * (len(row) - len(vals)) + vals)
        t = transpose(out)
        for _ in range((4 - d) % 4):
            t = rot90(t)
        return t
    return s, rule, {"d": d}


@gen("gravity")
def g_gravity_objects(rng, level):
    """Objects fall down as rigid bodies until they rest on the floor or another object."""
    s, cs = objects_input(rng, level)

    def rule(g):
        h, w = len(g), len(g[0])
        comps = components(g, 0, True)
        comps.sort(key=lambda cp: -max(y for y, x in cp[1]))
        out = blank(h, w)
        for c, p in comps:
            k = 0
            while all(y + k + 1 < h and out[y + k + 1][x] == 0 for y, x in p):
                k += 1
            for y, x in p:
                out[y + k][x] = g[y][x]
        return out
    return s, rule, {}


# ---------------------------------------------------------------- recolouring

@gen("recolor")
def g_color_map(rng, level):
    src = colors(rng, rng.randint(1, 3))
    dst = colors(rng, len(src))
    mp = dict(zip(src, dst))
    s, cs = sparse_input(rng, level, ncol=len(src))

    def s2(r):
        g = s(r)
        return [[src[cs.index(v)] if v else 0 for v in row] for row in g]

    def rule(g):
        return [[mp.get(v, v) for v in row] for row in g]
    return s2, rule, {}


@gen("recolor")
def g_neighbor_count(rng, level):
    """A cell becomes colour c if it has exactly k (or at least k) non-background neighbours."""
    k = rng.randint(1, 3)
    c_new = colors(rng, 1)[0]
    s, cs = sparse_input(rng, level, ncol=1, density=0.3)

    def rule(g):
        h, w = len(g), len(g[0])
        out = copy(g)
        for y in range(h):
            for x in range(w):
                if g[y][x] == 0:
                    n = sum(1 for a in (-1, 0, 1) for b in (-1, 0, 1) if (a or b) and 0 <= y + a < h and 0 <= x + b < w and g[y + a][x + b])
                    if n >= k + 2:
                        out[y][x] = c_new
        return out
    return s, rule, {}


@gen("recolor")
def g_majority_color(rng, level):
    """Every object takes the colour that is most common in the whole grid (count-dependent)."""
    s, cs = objects_input(rng, level, ncol=3)

    def rule(g):
        from collections import Counter
        cnt = Counter(v for r in g for v in r if v)
        m = cnt.most_common(2)
        if len(m) < 2 or m[0][1] == m[1][1]:
            return None
        return [[m[0][0] if v else 0 for v in r] for r in g]
    return s, rule, {}


# ---------------------------------------------------------------- counting

@gen("counting")
def g_count_bar(rng, level):
    what = rng.choice(["objects", "cells"])
    horiz = rng.random() < 0.5
    s, cs = objects_input(rng, level, ncol=1)

    def rule(g):
        n = len(components(g, 0, True)) if what == "objects" else sum(1 for r in g for v in r if v)
        if n < 1 or n > 30:
            return None
        c = next(v for r in g for v in r if v)
        return [[c] * n] if horiz else [[c] for _ in range(n)]
    return s, rule, {}


@gen("counting")
def g_most_frequent_color(rng, level):
    k = rng.choice([1, 2, 3])
    s, cs = objects_input(rng, level, ncol=3)

    def rule(g):
        from collections import Counter
        cnt = Counter(c for c, p in components(g, 0, True))
        m = cnt.most_common(2)
        if len(m) < 2 or m[0][1] == m[1][1]:
            return None
        return [[m[0][0]] * k for _ in range(k)]
    return s, rule, {}


@gen("counting")
def g_count_tile(rng, level):
    """The input is tiled n times, n = number of colours (count-dependent tiling)."""
    def s(r):
        h, w = r.randint(2, 3), r.randint(2, 3)
        cs = colors(r, r.randint(1, 3))
        return [[r.choice(cs + [0]) for _ in range(w)] for _ in range(h)]

    def rule(g):
        n = len({v for r in g for v in r if v})
        return [row * n for row in g]
    return s, rule, {}


# ---------------------------------------------------------------- symmetry and completion

@gen("symmetry")
def g_symmetrize(rng, level):
    kind = rng.choice(["lr", "ud", "both"])

    def s(r):
        h, w = size_for(r, level)
        cs = colors(r, r.randint(1, 3))
        return [[r.choice(cs) if r.random() < 0.3 else 0 for _ in range(w)] for _ in range(h)]

    def rule(g):
        out = copy(g)
        h, w = len(g), len(g[0])
        for y in range(h):
            for x in range(w):
                for yy, xx in ([(y, w - 1 - x)] if kind in ("lr", "both") else []) + ([(h - 1 - y, x)] if kind in ("ud", "both") else []) + ([(h - 1 - y, w - 1 - x)] if kind == "both" else []):
                    if g[yy][xx] and not out[y][x]:
                        out[y][x] = g[yy][xx]
        return out
    return s, rule, {}


@gen("symmetry")
def g_mirror_complete(rng, level):
    """A symmetric picture with a masked block; the output is the full picture."""
    mask_c = rng.choice(range(1, 10))

    def s(r):
        h, w = size_for(r, level, lo=6)
        half = [[r.choice([c for c in range(10) if c != mask_c]) for _ in range((w + 1) // 2)] for _ in range(h)]
        g = [row + row[::-1][w % 2:] for row in half]
        bh, bw = r.randint(2, max(2, h // 3)), r.randint(2, max(2, w // 3))
        bw = min(bw, w // 2)
        oy = r.randint(0, h - bh)
        ox = r.choice([r.randint(0, w // 2 - bw), r.randint((w + 1) // 2, w - bw)])   # one side only: solvable
        full = copy(g)
        for y in range(oy, oy + bh):
            for x in range(ox, ox + bw):
                g[y][x] = mask_c
        return [g, full]

    def rule(pair):
        return pair[1]
    return s, rule, {"paired": True}


@gen("completion")
def g_period_fill(rng, level):
    """A periodic (possibly skewed) pattern with holes of colour 0 is completed."""
    def s(r):
        h, w = size_for(r, level, lo=6)
        py, px, sk = r.randint(1, 4), r.randint(2, 4), r.randint(0, 2)
        cs = colors(r, r.randint(2, 4))
        tile = {(a, b): r.choice(cs) for a in range(py) for b in range(px)}
        full = [[tile[(y % py, (x + sk * (y // py)) % px)] for x in range(w)] for y in range(h)]
        g = copy(full)
        for _ in range(r.randint(1, 3)):
            bh, bw = r.randint(1, 3), r.randint(1, 3)
            oy, ox = r.randint(0, h - bh), r.randint(0, w - bw)
            for y in range(oy, oy + bh):
                for x in range(ox, ox + bw):
                    g[y][x] = 0
        return [g, full]
    return s, lambda pair: pair[1], {"paired": True}


# ---------------------------------------------------------------- inside / outside

@gen("inside")
def g_fill_enclosed(rng, level):
    c_new = colors(rng, 1)[0]
    frame_c = colors(rng, 1, avoid=(0, c_new))[0]

    def s(r):
        h, w = size_for(r, level, lo=7)
        shapes = []
        for _ in range(r.randint(1, [2, 3, 4, 6][level])):
            a, b = r.randint(3, 6), r.randint(3, 6)
            ring = {(y, x) for y in range(a) for x in range(b) if y in (0, a - 1) or x in (0, b - 1)}
            if r.random() < 0.3:   # an open frame (distractor): not enclosed
                ring.discard((0, b // 2))
            shapes.append((ring, frame_c))
        res = place_objects(r, h, w, shapes)
        return None if res is None else res[0]

    def rule(g):
        h, w = len(g), len(g[0])
        out = copy(g)
        seen = set()
        st = [(y, x) for y in range(h) for x in range(w) if (y in (0, h - 1) or x in (0, w - 1)) and g[y][x] == 0]
        seen.update(st)
        while st:
            y, x = st.pop()
            for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                p, q = y + a, x + b
                if 0 <= p < h and 0 <= q < w and (p, q) not in seen and g[p][q] == 0:
                    seen.add((p, q))
                    st.append((p, q))
        k = 0
        for y in range(h):
            for x in range(w):
                if g[y][x] == 0 and (y, x) not in seen:
                    out[y][x] = c_new
                    k += 1
        return out if k else None
    return s, rule, {}


@gen("inside")
def g_inside_frame_points(rng, level):
    """Points inside a rectangle frame become colour a, points outside colour b."""
    ca, cb, cf = colors(rng, 3)

    def s(r):
        h, w = size_for(r, level, lo=8)
        g = blank(h, w)
        a, b = r.randint(4, h - 1), r.randint(4, w - 1)
        oy, ox = r.randint(0, h - a), r.randint(0, w - b)
        for y in range(oy, oy + a):
            for x in range(ox, ox + b):
                if y in (oy, oy + a - 1) or x in (ox, ox + b - 1):
                    g[y][x] = cf
        for _ in range(r.randint(3, 8)):
            y, x = r.randrange(h), r.randrange(w)
            if g[y][x] == 0:
                g[y][x] = 5 if cf != 5 else 4
        return g

    def rule(g):
        pc = 5 if cf != 5 else 4
        fr = [(y, x) for y, r in enumerate(g) for x, v in enumerate(r) if v == cf]
        y0, y1 = min(y for y, x in fr), max(y for y, x in fr)
        x0, x1 = min(x for y, x in fr), max(x for y, x in fr)
        out = copy(g)
        ins = outs = 0
        for y, r in enumerate(g):
            for x, v in enumerate(r):
                if v == pc:
                    inside = y0 < y < y1 and x0 < x < x1
                    out[y][x] = ca if inside else cb
                    ins += inside
                    outs += not inside
        return out if ins and outs else None
    return s, rule, {}


# ---------------------------------------------------------------- copying and lines

@gen("copying")
def g_stamp_markers(rng, level):
    """Every marker pixel of colour m gets a fixed 3x3 stamp centred on it."""
    m = colors(rng, 1)[0]
    pat_c = colors(rng, 1, avoid=(0, m))[0]
    stamp = [[pat_c if rng.random() < 0.6 else 0 for _ in range(3)] for _ in range(3)]
    stamp[1][1] = m

    def s(r):
        h, w = size_for(r, level, lo=6)
        g = blank(h, w)
        for _ in range(r.randint(1, [2, 3, 4, 6][level])):
            y, x = r.randint(1, h - 2), r.randint(1, w - 2)
            if all(g[y + a][x + b] == 0 for a in range(-2, 3) for b in range(-2, 3) if 0 <= y + a < h and 0 <= x + b < w):
                g[y][x] = m
        return g

    def rule(g):
        out = copy(g)
        h, w = len(g), len(g[0])
        for y in range(h):
            for x in range(w):
                if g[y][x] == m:
                    for a in range(3):
                        for b in range(3):
                            if stamp[a][b] and 0 <= y + a - 1 < h and 0 <= x + b - 1 < w:
                                out[y + a - 1][x + b - 1] = stamp[a][b]
        return out
    return s, rule, {}


@gen("copying")
def g_copy_template(rng, level):
    """The one multi-colour shape is copied onto every single marker pixel (marker = top-left corner)."""
    m = colors(rng, 1)[0]

    def s(r):
        h, w = size_for(r, level, lo=8)
        tc = colors(r, 2, avoid=(0, m))
        sh = rand_shape(r, 3, 3, minc=3)
        tpl = {(y, x): r.choice(tc) for y, x in sh}
        tpl[(0, 0)] = tc[0]
        shapes = [(set(tpl), lambda y, x, tpl=tpl: tpl[(y, x)])]
        for _ in range(r.randint(1, 3)):
            shapes.append(({(0, 0)}, m))
        res = place_objects(r, h, w, shapes, gap=3)
        return None if res is None else res[0]

    def rule(g):
        comps = components(g, 0, True)
        multi = [p for c, p in components_multi(g)]
        big = [p for p in multi if len(p) > 1]
        if len(big) != 1:
            return None
        p = big[0]
        y0, x0 = min(y for y, x in p), min(x for y, x in p)
        tpl = [(y - y0, x - x0, g[y][x]) for y, x in p]
        if (0, 0) not in [(a, b) for a, b, c in tpl]:
            return None
        out = copy(g)
        h, w = len(g), len(g[0])
        for y in range(h):
            for x in range(w):
                if g[y][x] == m:
                    for a, b, c in tpl:
                        if 0 <= y + a < h and 0 <= x + b < w:
                            out[y + a][x + b] = c
        return out
    return s, rule, {}


def components_multi(g, bg=0):
    h, w = len(g), len(g[0])
    seen = [[False] * w for _ in range(h)]
    out = []
    for y in range(h):
        for x in range(w):
            if seen[y][x] or g[y][x] == bg:
                continue
            st, pts = [(y, x)], []
            seen[y][x] = True
            while st:
                a, b = st.pop()
                pts.append((a, b))
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        p, q = a + dy, b + dx
                        if 0 <= p < h and 0 <= q < w and not seen[p][q] and g[p][q] != bg:
                            seen[p][q] = True
                            st.append((p, q))
            out.append((None, pts))
    return out


@gen("lines")
def g_rays(rng, level):
    """Every pixel shoots a ray in a direction that depends on its colour, until the border."""
    cs = colors(rng, rng.randint(1, 3))
    dirs = {c: rng.choice([(0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (-1, -1)]) for c in cs}
    stop = rng.random() < 0.5

    def s(r):
        h, w = size_for(r, level, lo=6)
        g = blank(h, w)
        for _ in range(r.randint(1, [2, 3, 4, 5][level])):
            g[r.randrange(h)][r.randrange(w)] = r.choice(cs)
        return g

    def rule(g):
        out = copy(g)
        h, w = len(g), len(g[0])
        for y in range(h):
            for x in range(w):
                c = g[y][x]
                if c in dirs:
                    dy, dx = dirs[c]
                    p, q = y + dy, x + dx
                    while 0 <= p < h and 0 <= q < w:
                        if g[p][q] and stop:
                            break
                        if out[p][q] == 0:
                            out[p][q] = c
                        p, q = p + dy, q + dx
        return out
    return s, rule, {}


@gen("lines")
def g_connect_pairs(rng, level):
    """Two pixels of the same colour in one row or column are joined by a line."""
    line_c = rng.choice([None] + colors(rng, 1))

    def s(r):
        h, w = size_for(r, level, lo=6)
        g = blank(h, w)
        used_r, used_c = set(), set()
        for _ in range(r.randint(1, [2, 3, 4, 5][level])):
            c = r.choice(range(1, 10))
            if r.random() < 0.5:
                y = r.randrange(h)
                if y in used_r:
                    continue
                a, b = sorted(r.sample(range(w), 2))
                if b - a < 2 or any(g[y][x] for x in range(a, b + 1)):
                    continue
                g[y][a] = g[y][b] = c
                used_r.add(y)
            else:
                x = r.randrange(w)
                if x in used_c:
                    continue
                a, b = sorted(r.sample(range(h), 2))
                if b - a < 2 or any(g[y][x] for y in range(a, b + 1)):
                    continue
                g[a][x] = g[b][x] = c
                used_c.add(x)
        return g

    def rule(g):
        out = copy(g)
        h, w = len(g), len(g[0])
        k = 0
        for y in range(h):
            xs = [x for x in range(w) if g[y][x]]
            for i in range(len(xs) - 1):
                a, b = xs[i], xs[i + 1]
                if g[y][a] == g[y][b]:
                    for x in range(a + 1, b):
                        if out[y][x] == 0:
                            out[y][x] = line_c or g[y][a]
                            k += 1
        for x in range(w):
            ys = [y for y in range(h) if g[y][x]]
            for i in range(len(ys) - 1):
                a, b = ys[i], ys[i + 1]
                if g[a][x] == g[b][x]:
                    for y in range(a + 1, b):
                        if out[y][x] == 0:
                            out[y][x] = line_c or g[a][x]
                            k += 1
        return out if k else None
    return s, rule, {}


@gen("lines")
def g_outline(rng, level):
    c_new = colors(rng, 1)[0]
    s, cs = objects_input(rng, level, maxs=[3, 4, 5, 6][level])

    def rule(g):
        h, w = len(g), len(g[0])
        out = copy(g)
        for y in range(h):
            for x in range(w):
                if g[y][x] == 0 and any(0 <= y + a < h and 0 <= x + b < w and g[y + a][x + b] for a in (-1, 0, 1) for b in (-1, 0, 1)):
                    out[y][x] = c_new
        return out
    return s, rule, {}


# ---------------------------------------------------------------- separators and panels

@gen("panels")
def g_panel_boolean(rng, level):
    op = rng.choice(["and", "or", "xor", "nor"])
    sep = rng.choice(range(1, 10))
    ca, cb, co = colors(rng, 3, avoid=(0, sep))
    vertical = rng.random() < 0.5

    def s(r):
        h, w = r.randint(3, [4, 5, 6, 8][level]), r.randint(3, [4, 5, 6, 8][level])
        a = [[ca if r.random() < 0.5 else 0 for _ in range(w)] for _ in range(h)]
        b = [[cb if r.random() < 0.5 else 0 for _ in range(w)] for _ in range(h)]
        if vertical:
            return [ra + [sep] + rb for ra, rb in zip(a, b)]
        return a + [[sep] * w] + b

    def rule(g):
        if vertical:
            w = (len(g[0]) - 1) // 2
            a = [r[:w] for r in g]
            b = [r[w + 1:] for r in g]
        else:
            h = (len(g) - 1) // 2
            a, b = g[:h], g[h + 1:]
        f = {"and": lambda p, q: p and q, "or": lambda p, q: p or q, "xor": lambda p, q: p != q,
             "nor": lambda p, q: not p and not q}[op]
        return [[co if f(bool(x), bool(y)) else 0 for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]
    return s, rule, {}


# ---------------------------------------------------------------- more concepts (round 2)

@gen("copying")
def g_template_anchor(rng, level):
    """ARC style: one template contains a single cell of the anchor colour; every lone anchor pixel
    elsewhere gets a copy of the template placed so the anchor cells coincide."""
    anchor = colors(rng, 1)[0]

    def s(r):
        h, w = size_for(r, level, lo=9)
        tc = colors(r, 2, avoid=(0, anchor))
        sh = rand_shape(r, 3, 3, minc=4)
        cells = sorted(sh)
        ay, ax = r.choice(cells)
        tpl = {(y, x): (anchor if (y, x) == (ay, ax) else r.choice(tc)) for y, x in sh}
        shapes = [(set(tpl), lambda y, x, tpl=tpl: tpl[(y, x)])]
        for _ in range(r.randint(1, [2, 2, 3, 4][level])):
            shapes.append(({(0, 0)}, anchor))
        res = place_objects(r, h, w, shapes, gap=3)
        return None if res is None else res[0]

    def rule(g):
        groups = [p for c, p in components_multi(g)]
        big = [p for p in groups if len(p) > 1]
        if len(big) != 1:
            return None
        p = big[0]
        an = [(y, x) for y, x in p if g[y][x] == anchor]
        if len(an) != 1:
            return None
        ay, ax = an[0]
        tpl = [(y - ay, x - ax, g[y][x]) for y, x in p]
        out = copy(g)
        h, w = len(g), len(g[0])
        k = 0
        for q in groups:
            if len(q) == 1 and g[q[0][0]][q[0][1]] == anchor:
                y, x = q[0]
                k += 1
                for a, b, c in tpl:
                    if 0 <= y + a < h and 0 <= x + b < w:
                        out[y + a][x + b] = c
        return out if k else None
    return s, rule, {}


@gen("recolor")
def g_recolor_by_marker(rng, level):
    """Each grey object takes the colour of the single marker pixel touching it."""
    base = 5

    def s(r):
        h, w = size_for(r, level, lo=8)
        shapes = []
        for _ in range(r.randint(2, [2, 3, 4, 6][level])):
            sh = rand_shape(r, 3, 4, minc=3)
            mc = r.choice([c for c in range(1, 10) if c != base])
            cells = sorted(sh)
            y, x = r.choice(cells)
            col = {(a, b): base for a, b in sh}
            col[(y, x)] = mc
            shapes.append((set(col), lambda a, b, col=col: col[(a, b)]))
        res = place_objects(r, h, w, shapes, gap=1)
        return None if res is None else res[0]

    def rule(g):
        out = copy(g)
        for c, p in components_multi(g):
            cs = [g[y][x] for y, x in p if g[y][x] != base]
            if len(set(cs)) != 1:
                return None
            for y, x in p:
                out[y][x] = cs[0]
        return out
    return s, rule, {}


@gen("objects")
def g_draw_bbox(rng, level):
    """Draw the bounding rectangle (one cell outside) around every object."""
    frame = colors(rng, 1)[0]
    s0, cs = objects_input(rng, level, maxs=3)

    def s(r):
        g = s0(r)
        return g

    def rule(g):
        h, w = len(g), len(g[0])
        out = copy(g)
        for c, p in components(g, 0, True):
            y0, y1 = min(y for y, x in p) - 1, max(y for y, x in p) + 1
            x0, x1 = min(x for y, x in p) - 1, max(x for y, x in p) + 1
            for y in range(y0, y1 + 1):
                for x in range(x0, x1 + 1):
                    if (y in (y0, y1) or x in (x0, x1)) and 0 <= y < h and 0 <= x < w and out[y][x] == 0:
                        out[y][x] = frame
        return out
    return s, rule, {}


@gen("objects")
def g_odd_shape_out(rng, level):
    """Several copies of one shape and one different shape: output is the different one, cropped."""
    def s(r):
        h, w = size_for(r, level, lo=8)
        a = rand_shape(r, 3, 3, minc=3)
        b = rand_shape(r, 3, 3, minc=3)
        if a == b:
            return None
        cs = colors(r, 2)
        shapes = [(a, r.choice(cs)) for _ in range(r.randint(2, [2, 3, 4, 5][level]))] + [(b, r.choice(cs))]
        r.shuffle(shapes)
        res = place_objects(r, h, w, shapes)
        return None if res is None else res[0]

    def rule(g):
        from collections import Counter
        comps = components_multi(g)
        keys = []
        for c, p in comps:
            y0, x0 = min(y for y, x in p), min(x for y, x in p)
            keys.append(frozenset((y - y0, x - x0) for y, x in p))
        cnt = Counter(keys)
        odd = [i for i, k in enumerate(keys) if cnt[k] == 1]
        if len(odd) != 1 or len(cnt) != 2:
            return None
        p = comps[odd[0]][1]
        y0, y1 = min(y for y, x in p), max(y for y, x in p)
        x0, x1 = min(x for y, x in p), max(x for y, x in p)
        return [r[x0:x1 + 1] for r in g[y0:y1 + 1]]
    return s, rule, {}


@gen("gravity")
def g_move_to_bar(rng, level):
    """Objects slide toward a full-length bar on one side until they touch it (or another object)."""
    side = rng.randint(0, 3)
    bar = colors(rng, 1)[0]

    def s(r):
        h, w = size_for(r, level, lo=8)
        cs = colors(r, 2, avoid=(0, bar))
        shapes = [(rand_shape(r, 2, 2), r.choice(cs)) for _ in range(r.randint(1, [2, 3, 4, 5][level]))]
        res = place_objects(r, h - 1, w, shapes)
        if res is None:
            return None
        g = res[0] + [[bar] * w]
        for _ in range(side):
            g = rot90(g)
        return g

    def rule(g):
        t = g
        for _ in range((4 - side) % 4):
            t = rot90(t)
        h, w = len(t), len(t[0])
        comps = [(c, p) for c, p in components(t, 0, True) if c != bar]
        comps.sort(key=lambda cp: -max(y for y, x in cp[1]))
        out = [[v if v == bar else 0 for v in r] for r in t]
        for c, p in comps:
            k = 0
            while all(y + k + 1 < h and out[y + k + 1][x] == 0 for y, x in p):
                k += 1
            for y, x in p:
                out[y + k][x] = t[y][x]
        for _ in range(side):
            out = rot90(out)
        return out
    return s, rule, {}


@gen("recolor")
def g_denoise(rng, level):
    """Isolated pixels (no 8-neighbour of the same colour) are removed."""
    s0, cs = objects_input(rng, level, maxs=4)

    def s(r):
        g = s0(r)
        if g is None:
            return None
        return add_noise(r, g, 0.04 + 0.02 * level, cs)

    def rule(g):
        h, w = len(g), len(g[0])
        out = copy(g)
        k = 0
        for y in range(h):
            for x in range(w):
                if g[y][x] and not any(0 <= y + a < h and 0 <= x + b < w and (a or b) and g[y + a][x + b] == g[y][x]
                                       for a in (-1, 0, 1) for b in (-1, 0, 1)):
                    out[y][x] = 0
                    k += 1
        return out if k else None
    return s, rule, {}


@gen("counting")
def g_scale_by_colors(rng, level):
    """The input is scaled up by the number of colours it contains (a count-dependent size)."""
    def s(r):
        h, w = r.randint(2, 3), r.randint(2, 3)
        cs = colors(r, r.randint(1, 3))
        return [[r.choice(cs + [0]) for _ in range(w)] for _ in range(h)]

    def rule(g):
        k = len({v for r in g for v in r if v})
        if k < 1 or len(g) * k > 30 or len(g[0]) * k > 30:
            return None
        return [[v for v in row for _ in range(k)] for row in g for _ in range(k)]
    return s, rule, {}


@gen("panels")
def g_panel_majority(rng, level):
    """A grid of separator-delimited panels: output has one cell per panel, its majority colour."""
    sep = rng.choice(range(1, 10))

    def s(r):
        ny, nx = r.randint(2, 4), r.randint(2, 4)
        ph, pw = r.randint(2, [3, 3, 4, 5][level]), r.randint(2, [3, 3, 4, 5][level])
        cs = colors(r, 3, avoid=(0, sep))
        H, W = ny * ph + ny - 1, nx * pw + nx - 1
        if H > 30 or W > 30:
            return None
        g = blank(H, W)
        for i in range(ny):
            for j in range(nx):
                main = r.choice(cs + [0])
                for a in range(ph):
                    for b in range(pw):
                        g[i * (ph + 1) + a][j * (pw + 1) + b] = main if r.random() < 0.75 else r.choice(cs)
        for i in range(1, ny):
            g[i * (ph + 1) - 1] = [sep] * W
        for j in range(1, nx):
            for y in range(H):
                g[y][j * (pw + 1) - 1] = sep
        return g

    def rule(g):
        from collections import Counter
        H, W = len(g), len(g[0])
        rows = [y for y in range(H) if all(v == sep for v in g[y])]
        cols = [x for x in range(W) if all(g[y][x] == sep for y in range(H))]
        ys = [-1] + rows + [H]
        xs = [-1] + cols + [W]
        out = []
        for a, b in zip(ys, ys[1:]):
            row = []
            for c, d in zip(xs, xs[1:]):
                cnt = Counter(g[y][x] for y in range(a + 1, b) for x in range(c + 1, d)).most_common(2)
                if not cnt or (len(cnt) > 1 and cnt[0][1] == cnt[1][1]):
                    return None
                row.append(cnt[0][0])
            out.append(row)
        return out
    return s, rule, {}


@gen("completion")
def g_mosaic_repair(rng, level):
    """A periodic mosaic with noise pixels (not a separate mask colour) is cleaned up."""
    def s(r):
        h, w = size_for(r, level, lo=8)
        py, px = r.randint(2, 4), r.randint(2, 4)
        cs = colors(r, r.randint(2, 4), avoid=())
        tile = {(a, b): r.choice(cs) for a in range(py) for b in range(px)}
        full = [[tile[(y % py, x % px)] for x in range(w)] for y in range(h)]
        g = copy(full)
        for _ in range(max(2, h * w // 25)):
            g[r.randrange(h)][r.randrange(w)] = r.choice(range(10))
        return [g, full] if g != full else None
    return s, lambda pair: pair[1], {"paired": True}


@gen("symmetry")
def g_masked_symmetric_crop(rng, level):
    """A mirror-symmetric picture has a masked block; the output is what the block hides."""
    mask_c = rng.choice(range(1, 10))

    def s(r):
        n = r.randint(8, [10, 12, 16, 20][level])
        half = [[r.choice([c for c in range(10) if c != mask_c]) for _ in range((n + 1) // 2)] for _ in range(n)]
        full = [row + row[::-1][n % 2:] for row in half]
        full = [[full[y][x] if y <= x else full[x][y] for x in range(n)] for y in range(n)]
        bh, bw = r.randint(2, 4), r.randint(2, 4)
        oy, ox = r.randint(0, n - bh), r.randint(0, n - bw)
        g = copy(full)
        for y in range(oy, oy + bh):
            for x in range(ox, ox + bw):
                g[y][x] = mask_c
        return [g, [row[ox:ox + bw] for row in full[oy:oy + bh]]]
    return s, lambda pair: pair[1], {"paired": True}


@gen("recolor")
def g_legend_recolor(rng, level):
    """A legend in the top-left corner lists colour pairs (a above b); objects of colour a become b.
    The pairs change from example to example (ARC-AGI-2 style: the rule is read from the grid)."""
    def s(r):
        h, w = size_for(r, level, lo=9)
        k = r.randint(2, 3)
        src = colors(r, k)
        dst = colors(r, k, avoid=tuple([0] + src))
        g = blank(h, w)
        for i, (a, b) in enumerate(zip(src, dst)):
            g[0][2 * i] = a
            g[1][2 * i] = b
        for x in range(2 * k):
            g[2][x] = 5 if 5 not in src + dst else 8
        shapes = [(rand_shape(r, 3, 3), r.choice(src)) for _ in range(r.randint(2, [3, 4, 5, 7][level]))]
        res = place_objects(r, h - 4, w, shapes)
        if res is None:
            return None
        body = res[0]
        out = g[:4] + body
        mp = dict(zip(src, dst))
        res_out = copy(out)
        for y in range(4, h):
            for x in range(w):
                if out[y][x] in mp:
                    res_out[y][x] = mp[out[y][x]]
        return [out, res_out]
    return s, lambda pair: pair[1], {"paired": True}


@gen("objects")
def g_conditional_rules(rng, level):
    """Two interacting rules with a per-object condition: objects of colour A are recoloured by their size
    (big vs small), objects of colour B are deleted or kept depending on whether they touch the border."""
    A, B = colors(rng, 2)
    big_c, small_c = colors(rng, 2, avoid=(0, A, B))
    k = rng.randint(2, 3)

    def s(r):
        h, w = size_for(r, level, lo=8)
        shapes = [(rand_shape(r, 3, 3), r.choice([A, B])) for _ in range(r.randint(3, [4, 5, 6, 8][level]))]
        res = place_objects(r, h, w, shapes)
        return None if res is None else res[0]

    def rule(g):
        h, w = len(g), len(g[0])
        out = copy(g)
        kinds = set()
        for c, p in components(g, 0, True):
            if c == A:
                nc = big_c if len(p) > k else small_c
                kinds.add(nc)
                for y, x in p:
                    out[y][x] = nc
            elif c == B and any(y in (0, h - 1) or x in (0, w - 1) for y, x in p):
                kinds.add("del")
                for y, x in p:
                    out[y][x] = 0
        return out if len(kinds) >= 2 else None
    return s, rule, {}


@gen("counting")
def g_sort_bars(rng, level):
    """Vertical bars standing on the floor are sorted by height (ascending or descending), colours kept."""
    asc = rng.random() < 0.5

    def s(r):
        n = r.randint(3, [4, 5, 7, 9][level])
        h = r.randint(4, [6, 8, 10, 14][level])
        hs = [r.randint(1, h) for _ in range(n)]
        if len(set(hs)) < n:
            return None
        cs = [r.choice(range(1, 10)) for _ in range(n)]
        g = blank(h, 2 * n - 1)
        for i, (k, c) in enumerate(zip(hs, cs)):
            for y in range(h - k, h):
                g[y][2 * i] = c
        return g

    def rule(g):
        h, w = len(g), len(g[0])
        bars = []
        for x in range(0, w, 2):
            k = sum(1 for y in range(h) if g[y][x])
            c = g[h - 1][x]
            bars.append((k, c))
        bars.sort(key=lambda kc: kc[0], reverse=not asc)
        out = blank(h, w)
        for i, (k, c) in enumerate(bars):
            for y in range(h - k, h):
                out[y][2 * i] = c
        return out
    return s, rule, {}


@gen("counting")
def g_count_to_square(rng, level):
    """Output: an n x n square in the colour of the largest object, n = number of objects."""
    s, cs = objects_input(rng, level)

    def rule(g):
        comps = components(g, 0, True)
        sizes = sorted(len(p) for c, p in comps)
        if len(comps) < 2 or sizes[-1] == sizes[-2]:
            return None
        c = [c for c, p in comps if len(p) == sizes[-1]][0]
        n = len(comps)
        return [[c] * n for _ in range(n)]
    return s, rule, {}


# ---------------------------------------------------------------- composition of rules (harder)

SAME_SHAPE = ["g_dihedral", "g_gravity_cells", "g_color_map", "g_symmetrize", "g_outline", "g_rays", "g_border_objects",
              "g_delete_small", "g_recolor_by_size_rank", "g_neighbor_count", "g_majority_color", "g_stamp_markers",
              "g_fill_enclosed", "g_connect_pairs", "g_gravity_objects", "g_recolor_by_marker", "g_draw_bbox",
              "g_denoise", "g_template_anchor", "g_move_to_bar"]
SHAPE_CHANGING = ["g_crop_content", "g_scale", "g_tile", "g_crop_largest", "g_odd_shape_out", "g_panel_majority"]


def make_chain(rng, level, parts):
    """Compose rules: the sampler of the first part, then each rule in turn. Later rules must accept the
    earlier output (they return None otherwise, and the pair is redrawn)."""
    made = []
    for name in parts:
        r = GENS[name][1](rng, level)
        if r is None or r[2].get("paired"):
            return None
        made.append(r)
    s0 = made[0][0]

    def rule(g):
        for s, f, m in made:
            g = f(g)
            if g is None:
                return None
        return g
    return s0, rule, {"chain": parts}


CHAIN_EXCLUDE = set()   # generators held out of chains (set by the split in make.py)
CHAIN_REQUIRE = set()   # if set, every chain must use one of these


def chain_gen(k):
    def fn(rng, level):
        same = [g for g in SAME_SHAPE if g not in CHAIN_EXCLUDE]
        last = same + [g for g in SHAPE_CHANGING if g not in CHAIN_EXCLUDE]
        parts = [rng.choice(same) for _ in range(k - 1)] + [rng.choice(last)]
        if CHAIN_REQUIRE and not (set(parts) & CHAIN_REQUIRE):
            parts[rng.randrange(k - 1)] = rng.choice(sorted(CHAIN_REQUIRE & set(SAME_SHAPE)))
        return make_chain(rng, level, parts)
    fn.__name__ = f"chain{k}"
    return fn


for _k in (2, 3, 4):
    GENS[f"chain{_k}"] = ("chains", chain_gen(_k))
    FAMILIES.setdefault("chains", []).append(f"chain{_k}")


# ---------------------------------------------------------------- making tasks

def _ok(g):
    return g is not None and 0 < len(g) <= 30 and 0 < len(g[0]) <= 30 and all(len(r) == len(g[0]) for r in g) and \
        all(isinstance(v, int) and 0 <= v <= 9 for r in g for v in r)


def make_task(name, level, seed, n_train=None, noise=0.0, registry=None):
    """Returns a task dict {"train": [...], "test": [...]} or None."""
    reg = registry if registry is not None else GENS
    rng = random.Random(f"{name}:{level}:{seed}")
    made = reg[name][1](rng, level)
    if made is None:
        return None
    sampler, rule, meta = made
    n = n_train or rng.randint(3, 4)
    pairs = []
    tries = 0
    while len(pairs) < n + 1 and tries < 60:
        tries += 1
        try:
            x = sampler(rng)
        except (ValueError, IndexError, KeyError, ZeroDivisionError):
            continue
        if x is None:
            continue
        if meta.get("paired"):
            a, b = x
        else:
            a = x
            if noise and level >= 2:
                a = add_noise(rng, copy(a), noise, [rng.randint(1, 9)])
            try:
                b = rule(copy(a))
            except (ValueError, IndexError, KeyError, ZeroDivisionError):
                continue
        if not (_ok(a) and _ok(b)):
            continue
        if any(a == p["input"] for p in pairs):
            continue
        pairs.append({"input": a, "output": b})
    if len(pairs) < n + 1:
        return None
    if all(p["input"] == p["output"] for p in pairs):
        return None
    if len({str(p["output"]) for p in pairs}) == 1 and len(pairs) > 2:
        return None
    return {"train": pairs[:n], "test": pairs[n:], "gen": name, "family": reg[name][0], "level": level, "seed": seed,
            "parts": meta.get("chain", [name])}
