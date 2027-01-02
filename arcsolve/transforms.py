"""Whole-grid unary transforms used by the composition search."""
from collections import Counter
from .g import (components, G, shape, ok, cells, counts, bg_of, full, T, fliplr, flipud, rot90, rot180, rot270, antiT,
                crop, nonbg_bbox, objects, panels, split_lines, segments, recolor, color_regions)

PH = 10  # placeholder colour, mapped to a real colour by the final colour map


def crop_nonbg(g):
    bg = bg_of(g)
    b = nonbg_bbox(g, bg)
    return crop(g, *b) if b else None


def crop_non0(g):
    b = nonbg_bbox(g, 0)
    return crop(g, *b) if b else None


def _obj_pick(g, key, diag, multi, maskit, reverse=False):
    obs = objects(g, None, diag, multi)
    if len(obs) < 2:
        return None
    vals = sorted(obs, key=key, reverse=reverse)
    if key(vals[0]) == key(vals[1]):
        return None
    o = vals[0]
    return o.mask() if maskit else o.crop()


def make_obj_picks():
    out = []
    for diag in (False, True):
        for multi in (False, True):
            for maskit in (False, True):
                tag = f"{'d' if diag else 'o'}{'m' if multi else 's'}{'k' if maskit else 'c'}"
                for kname, key, rev in [("big", lambda o: o.size, True), ("small", lambda o: o.size, False),
                                        ("other", lambda o: sum(1 for r in o.crop() for v in r if v != o.bg) - o.size, True),
                                        ("bboxbig", lambda o: o.h * o.w, True),
                                        ("ncol", lambda o: len(o.colors), True)]:
                    out.append((f"pick_{kname}_{tag}", (lambda k, d, m, mk, r: lambda g: _obj_pick(g, k, d, m, mk, r))(key, diag, multi, maskit, rev)))
    return out


def compress_dups(g):
    rows = [g[0]] + [g[i] for i in range(1, len(g)) if g[i] != g[i - 1]]
    t = T(rows)
    cols = [t[0]] + [t[i] for i in range(1, len(t)) if t[i] != t[i - 1]]
    return T(cols)


def remove_bg_lines(g):
    bg = bg_of(g)
    rows = [r for r in g if any(v != bg for v in r)]
    if not rows:
        return None
    t = [c for c in T(rows) if any(v != bg for v in c)]
    return T(t) if t else None


def remove_sep_lines(g):
    sp = split_lines(g)
    if not sp:
        return None
    c, rows, cols = sp
    rr = [r for i, r in enumerate(g) if i not in rows]
    t = [col for j, col in enumerate(T(rr)) if j not in cols]
    return T(t) if t else None


def upscale(g, k):
    if len(g) * k > 30 or len(g[0]) * k > 30:
        return None
    return tuple(tuple(v for v in r for _ in range(k)) for r in g for _ in range(k))


def downscale(g):
    """Inverse of upscale when the grid consists of uniform k x k blocks (largest k)."""
    h, w = shape(g)
    for k in range(min(h, w), 1, -1):
        if h % k or w % k:
            continue
        good = all(g[y][x] == g[y - y % k][x - x % k] for y in range(h) for x in range(w))
        if good:
            return tuple(tuple(g[y][x] for x in range(0, w, k)) for y in range(0, h, k))
    return None


def down_robust(g):
    """Downscale by the largest factor whose blocks each have a clear (>= 70%) majority colour."""
    h, w = shape(g)
    for k in range(min(h, w) // 2, 1, -1):
        if h % k or w % k:
            continue
        out = []
        good = True
        for by in range(0, h, k):
            row = []
            for bx in range(0, w, k):
                c = Counter(g[y][x] for y in range(by, by + k) for x in range(bx, bx + k)).most_common(1)[0]
                if c[1] < 0.7 * k * k:
                    good = False
                    break
                row.append(c[0])
            if not good:
                break
            out.append(tuple(row))
        if good:
            return tuple(out)
    return None


def downscale_runs(g):
    """Collapse runs of equal rows and equal columns (blocks of uneven size)."""
    return compress_dups(g)


def tile(g, a, b):
    if len(g) * a > 30 or len(g[0]) * b > 30:
        return None
    return tuple(r * b for r in g) * a


def mirror_h(g):
    return tuple(r + r[::-1] for r in g)


def mirror_v(g):
    return g + g[::-1]


def mirror_4(g):
    return mirror_v(mirror_h(g))


def mirror_h_rev(g):
    return tuple(r[::-1] + r for r in g)


def mirror_v_rev(g):
    return g[::-1] + g


def half(g, which):
    h, w = shape(g)
    if which == 0:
        return g[: h // 2] if h >= 2 else None
    if which == 1:
        return g[(h + 1) // 2:] if h >= 2 else None
    if which == 2:
        return tuple(r[: w // 2] for r in g) if w >= 2 else None
    return tuple(r[(w + 1) // 2:] for r in g) if w >= 2 else None


def gravity(g, d):
    """d=0 down,1 up,2 right,3 left: non-bg cells slide."""
    bg = bg_of(g)
    if d >= 2:
        return T(gravity(T(g), d - 2)) if g else None
    cols = []
    for col in T(g):
        vals = [v for v in col if v != bg]
        pad = [bg] * (len(col) - len(vals))
        cols.append(tuple(pad + vals) if d == 0 else tuple(vals + pad))
    return T(cols)


def fill_enclosed(g):
    """Background regions not touching the border get the placeholder colour."""
    bg = bg_of(g)
    h, w = shape(g)
    m = [list(r) for r in g]
    changed = False
    for c, pts in color_regions(g):
        if c != bg:
            continue
        if any(y in (0, h - 1) or x in (0, w - 1) for y, x in pts):
            continue
        for y, x in pts:
            m[y][x] = PH
        changed = True
    return G(m)


def fill_enclosed_rect(g, square=False, border_ok=False):
    bg = bg_of(g)
    h, w = shape(g)
    m = [list(r) for r in g]
    changed = False
    for c, pts in color_regions(g):
        if c != bg or (not border_ok and any(y in (0, h - 1) or x in (0, w - 1) for y, x in pts)):
            continue
        ys = [p[0] for p in pts]
        xs = [p[1] for p in pts]
        hh, ww = max(ys) - min(ys) + 1, max(xs) - min(xs) + 1
        if hh * ww != len(pts) or (square and hh != ww):
            continue
        for y, x in pts:
            m[y][x] = PH
        changed = True
    return G(m)


def outline_objects(g):
    """Interior cells of each object become placeholder (keeps border)."""
    bg = bg_of(g)
    h, w = shape(g)
    m = [list(r) for r in g]
    ch = False
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            v = g[y][x]
            if v != bg and all(g[y + a][x + b] == v for a, b in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1))):
                m[y][x] = PH
                ch = True
    return G(m)


def bbox_fill(g):
    """Fill bounding box of each single-colour object (bg cells inside get placeholder)."""
    bg = bg_of(g)
    m = [list(r) for r in g]
    ch = False
    for o in objects(g, bg, True, False):
        for y in range(o.y0, o.y1):
            for x in range(o.x0, o.x1):
                if m[y][x] == bg:
                    m[y][x] = PH
                    ch = True
    return G(m)


def symmetrize(g, kind):
    bg = bg_of(g)
    h, w = shape(g)
    fs = {0: [fliplr], 1: [flipud], 2: [fliplr, flipud, rot180], 3: [T], 4: [rot90, rot180, rot270],
          5: [fliplr, flipud, rot180, T, rot90, rot270, antiT]}[kind]
    m = [list(r) for r in g]
    for f in fs:
        z = f(g)
        if shape(z) != (h, w):
            return None
        for y in range(h):
            for x in range(w):
                if m[y][x] == bg and z[y][x] != bg:
                    m[y][x] = z[y][x]
    return G(m)


def keep_color_mask(g, rank):
    """Keep only the rank-th most common non-bg colour."""
    bg = bg_of(g)
    cs = [c for c, n in counts(g).most_common() if c != bg]
    if rank >= len(cs):
        return None
    c = cs[rank] if rank >= 0 else cs[rank]
    return tuple(tuple(v if v == c else bg for v in r) for r in g)


def frame_objects(g, diag, gap):
    """Draw the bounding rectangle of each object `gap` cells outside it, on background cells only (PH)."""
    bg = bg_of(g)
    h, w = shape(g)
    obs = objects(g, bg, diag, False)
    if not obs or len(obs) > 30:
        return None
    m = [list(r) for r in g]
    for o in obs:
        y0, x0, y1, x1 = o.y0 - gap, o.x0 - gap, o.y1 - 1 + gap, o.x1 - 1 + gap
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                if (y in (y0, y1) or x in (x0, x1)) and 0 <= y < h and 0 <= x < w and m[y][x] == bg:
                    m[y][x] = PH
    return G(m)


def shoot_to_contact(g, max_size=1, big_only=False):
    """Every small object (<= max_size cells) draws straight lines (4 directions) over background toward
    any cell of another colour it would hit, stopping at contact; lines take the object's colour. Lines that would run off
    the grid are not drawn."""
    bg = bg_of(g)
    h, w = shape(g)
    obs = objects(g, bg, True, False)
    if not obs or len(obs) > 40:
        return None
    m = [list(r) for r in g]
    ch = False
    bigcells = None
    if big_only:
        mx = max(o.size for o in obs)
        bigcells = {p for o in obs if o.size == mx for p in o.pts}
    for o in obs:
        if o.size > max_size:
            continue
        for y, x in o.pts:
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, b = y + dy, x + dx
                seg = []
                while 0 <= a < h and 0 <= b < w and g[a][b] == bg:
                    seg.append((a, b))
                    a, b = a + dy, b + dx
                if 0 <= a < h and 0 <= b < w and g[a][b] != o.color and seg and (bigcells is None or (a, b) in bigcells):
                    for p, q in seg:
                        m[p][q] = o.color
                        ch = True
    return G(m) if ch else None


def sweep_pointer(g, away, trail):
    """Objects with exactly one cell of a minority colour point in a direction (sign of the vector from the
    object's centre to that cell, or the opposite). trail=False: a line of the minority colour runs from
    the object's edge to the border; trail=True: the whole object is copied step by step to the border."""
    bg = bg_of(g)
    h, w = shape(g)
    obs = objects(g, bg, True, True)
    if not obs or len(obs) > 20:
        return None
    m = [list(r) for r in g]
    ch = False
    for o in obs:
        cs = o.colors.most_common()
        if len(cs) != 2 or cs[1][1] != 1:
            continue
        mc = cs[1][0]
        my, mx = [(y, x) for y, x in o.pts if g[y][x] == mc][0]
        cy = sum(y for y, x in o.pts) / o.size
        cx = sum(x for y, x in o.pts) / o.size
        dy = (my > cy + 0.01) - (my < cy - 0.01)
        dx = (mx > cx + 0.01) - (mx < cx - 0.01)
        if away:
            dy, dx = -dy, -dx
        if not (dy or dx):
            continue
        if trail:
            m[my][mx] = cs[0][0]
            k = 1
            while True:
                moved = [(y + k * dy, x + k * dx) for y, x in o.pts]
                inside = [(a, b, g[y][x]) for (a, b), (y, x) in zip(moved, o.pts) if 0 <= a < h and 0 <= b < w]
                if not inside:
                    break
                for a, b, v in inside:
                    if m[a][b] == bg:
                        m[a][b] = cs[0][0]
                        ch = True
                k += 1
                if k > 30:
                    break
        else:
            pts = set(o.pts)
            a, b = my, mx
            while (a, b) in pts or (0 <= a < h and 0 <= b < w and (a, b) in pts):
                a, b = a + dy, b + dx
            while 0 <= a < h and 0 <= b < w:
                if m[a][b] == bg:
                    m[a][b] = mc
                    ch = True
                a, b = a + dy, b + dx
    return G(m) if ch else None


def complete_templates(g, views=False):
    """Partial copies of a multi-colour template are completed: the largest multi-colour objects are the
    templates; every other object whose cells all match a template placed at some offset (and, with
    views=True, under one of the 8 symmetries) gets the template's missing cells."""
    from .g import VIEWS
    bg = bg_of(g)
    h, w = shape(g)
    obs = objects(g, bg, True, True)
    if not obs or len(obs) > 30:
        return None
    tpls = [o for o in obs if len(o.colors) >= 2 and o.size <= 16]
    if not tpls or len(tpls) > 6 or h * w > 600:
        return None
    shapes = []
    for o in tpls:
        cells = {(y - o.y0, x - o.x0): g[y][x] for y, x in o.pts}
        grid = [[bg] * o.w for _ in range(o.h)]
        for (y, x), v in cells.items():
            grid[y][x] = v
        base = tuple(tuple(r) for r in grid)
        for V in (VIEWS if views else VIEWS[:1]):
            z = V(base)
            shapes.append({(y, x): v for y, r in enumerate(z) for x, v in enumerate(r) if v != bg})
    # candidate placements: every offset where the template overlaps some non-background cells and
    # agrees with every non-background cell under it; greedy by the number of agreeing cells, a single
    # agreeing cell only counts if it is the template's unique (core) colour
    tmpl_cells = {(y, x) for o in tpls for y, x in o.pts}
    cands = []
    for T in shapes:
        from collections import Counter as _C
        cc = _C(T.values())
        core = {v for v, n in cc.items() if n == 1}
        for (ty, tx), tv in T.items():
            for y in range(h):
                for x in range(w):
                    if g[y][x] != tv:
                        continue
                    dy, dx = y - ty, x - tx
                    place = {(a + dy, b + dx): v for (a, b), v in T.items()}
                    if not all(0 <= a < h and 0 <= b < w for a, b in place):
                        continue
                    agree = 0
                    bad = False
                    for (a, b), v in place.items():
                        u = g[a][b]
                        if u == bg:
                            continue
                        if u != v:
                            bad = True
                            break
                        agree += 1
                    if bad or agree == len(place):
                        continue
                    if agree == 1 and tv not in core:
                        continue
                    cands.append((-agree, sorted(place.items())))
    cands.sort()
    m = [list(r) for r in g]
    used = set(tmpl_cells)
    ch = False
    for neg, place in cands:
        occupied = [(a, b) for (a, b), v in place if g[a][b] != bg]
        if any(p in used for p in occupied):
            continue
        used.update(occupied)
        for (a, b), v in place:
            if m[a][b] == bg:
                m[a][b] = v
                ch = True
    return G(m) if ch else None


def cut_through(g):
    """A single cell of another colour inside a solid band (a hole or a dot) is extended across the band,
    perpendicular to the band's long side, in the dot's colour."""
    from .g import color_regions
    h, w = shape(g)
    m = [list(r) for r in g]
    ch = False
    reg = {}
    for c, pts in color_regions(g):
        for p in pts:
            reg[p] = (c, pts)
    for y in range(h):
        for x in range(w):
            v = g[y][x]
            nb = [reg.get((y + a, x + b)) for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))]
            if any(n is None for n in nb) or len({id(n[1]) for n in nb}) != 1 or nb[0][0] == v:
                continue
            c, pts = nb[0]
            if len(pts) < 6:
                continue
            ys = [p[0] for p in pts]
            xs = [p[1] for p in pts]
            y0, y1, x0, x1 = min(ys), max(ys), min(xs), max(xs)
            line = [(yy, x) for yy in range(y0, y1 + 1)] if (x1 - x0) >= (y1 - y0) else [(y, xx) for xx in range(x0, x1 + 1)]
            for p, q in line:
                if g[p][q] == c:
                    m[p][q] = v
                    ch = True
    return G(m) if ch else None


def stair_bar(g):
    """A horizontal bar starting at the left edge grows a staircase: rows above get one more cell per row
    (PH), rows below one fewer (11)."""
    bg = bg_of(g)
    h, w = shape(g)
    bars = [y for y in range(h) if g[y][0] != bg]
    if len(bars) != 1:
        return None
    y0 = bars[0]
    c = g[y0][0]
    L = 0
    while L < w and g[y0][L] == c:
        L += 1
    if any(g[y][x] != bg for y in range(h) for x in range(w) if not (y == y0 and x < L)):
        return None
    m = [list(r) for r in g]
    for y in range(h):
        k = L + (y0 - y)
        for x in range(max(0, min(k, w))):
            if y != y0:
                m[y][x] = PH if y < y0 else 11
    return G(m)


def max_objects_columns(g):
    """The largest objects (all of the maximum size), left to right, as columns of their colour whose
    height is that size."""
    bg = bg_of(g)
    obs = objects(g, bg, False, False)
    if not obs:
        return None
    mx = max(o.size for o in obs)
    big = sorted((o for o in obs if o.size == mx), key=lambda o: (o.x0, o.y0))
    if mx > 30 or len(big) > 30:
        return None
    return tuple(tuple(o.color for o in big) for _ in range(mx))


def fit_into_holes(g):
    """Free objects move into the hole (a background region enclosed by another object) that has exactly
    their shape; matched objects are erased from where they were."""
    from .g import color_regions
    bg = bg_of(g)
    h, w = shape(g)
    holes = []
    for c, pts in color_regions(g):
        if c != bg or any(y in (0, h - 1) or x in (0, w - 1) for y, x in pts) or len(pts) > 30:
            continue
        y0 = min(y for y, x in pts)
        x0 = min(x for y, x in pts)
        holes.append((frozenset((y - y0, x - x0) for y, x in pts), y0, x0))
    if not holes:
        return None
    obs = [o for o in objects(g, bg, False, False) if o.size <= 30]
    m = [list(r) for r in g]
    used = set()
    ch = False
    for hk, y0, x0 in holes:
        cands = [(abs(o.y0 - y0) + abs(o.x0 - x0), i, o) for i, o in enumerate(obs) if i not in used and o.shape_key() == hk]
        if not cands:
            continue
        _, i, o = min(cands)
        used.add(i)
        for y, x in o.pts:
            m[y][x] = bg
        for dy, dx in hk:
            m[y0 + dy][x0 + dx] = o.color
        ch = True
    return G(m) if ch else None


def reflect_across_lines(g, keep):
    """Each object is reflected across the nearest straight segment (3+ cells of one colour in a row or
    column) whose span covers it; keep=False moves it, keep=True adds the mirror image."""
    bg = bg_of(g)
    h, w = shape(g)
    segs = []
    for y in range(h):
        x = 0
        while x < w:
            c = g[y][x]
            x1 = x
            while x1 < w and g[y][x1] == c:
                x1 += 1
            if c != bg and x1 - x >= 3:
                segs.append(("h", y, x, x1 - 1, c))
            x = x1
    for x in range(w):
        y = 0
        while y < h:
            c = g[y][x]
            y1 = y
            while y1 < h and g[y1][x] == c:
                y1 += 1
            if c != bg and y1 - y >= 3:
                segs.append(("v", x, y, y1 - 1, c))
            y = y1
    if not segs:
        return None
    # the mirror colour is the colour of the longest segment; only its segments are mirrors
    mc = max(segs, key=lambda sg: sg[3] - sg[2])[4]
    segs = [sg for sg in segs if sg[4] == mc]
    if len(segs) > 20:
        return None
    seg_colors = {mc}
    obs = [o for o in objects(g, bg, True, False) if o.color not in seg_colors]
    if not obs or len(obs) > 10:
        return None
    m = [list(r) for r in g]
    ch = False
    for o in obs:
        best = None
        for kind, a, lo, hi, c in segs:
            if kind == "h" and lo <= o.x0 and o.x1 - 1 <= hi and (o.y1 - 1 < a or o.y0 > a):
                d = min(abs(y - a) for y, x in o.pts)
            elif kind == "v" and lo <= o.y0 and o.y1 - 1 <= hi and (o.x1 - 1 < a or o.x0 > a):
                d = min(abs(x - a) for y, x in o.pts)
            else:
                continue
            if best is None or d < best[0]:
                best = (d, kind, a)
        if best is None:
            continue
        _, kind, a = best
        new = [((2 * a - y, x) if kind == "h" else (y, 2 * a - x), g[y][x]) for y, x in o.pts]
        if not all(0 <= y < h and 0 <= x < w for (y, x), v in new):
            continue
        if not keep:
            for y, x in o.pts:
                m[y][x] = bg
        for (y, x), v in new:
            m[y][x] = v
        ch = True
    return G(m) if ch else None


def scale_into_frame(g):
    """Four single cells of one colour mark the corners of a frame. A small multi-colour template outside
    the frame is scaled by the factor that makes it agree with the (partial) content inside the frame and
    drawn there; the output is the frame with its corners."""
    bg = bg_of(g)
    h, w = shape(g)
    obs = objects(g, bg, True, True)
    pos = {}
    for y in range(h):
        for x in range(w):
            if g[y][x] != bg:
                pos.setdefault(g[y][x], []).append((y, x))
    frame = None
    for c, pts in pos.items():
        if len(pts) == 4:
            ys = sorted({y for y, x in pts})
            xs = sorted({x for y, x in pts})
            if len(ys) == 2 and len(xs) == 2 and ys[1] - ys[0] >= 2 and xs[1] - xs[0] >= 2:
                frame = (ys[0], xs[0], ys[1], xs[1], c)
    if frame is None:
        return None
    y0, x0, y1, x1, fc = frame
    inside = lambda y, x: y0 < y < y1 and x0 < x < x1
    corners = {(y0, x0), (y0, x1), (y1, x0), (y1, x1)}
    tpl = [o for o in obs if o.size > 1 and not any(inside(y, x) or (y, x) in corners for y, x in o.pts) and len(o.colors) >= 2]
    if len(tpl) != 1:
        return None
    t = tpl[0]
    tc = [(y - t.y0, x - t.x0, g[y][x]) for y, x in t.pts]
    content = {(y, x): g[y][x] for y in range(y0 + 1, y1) for x in range(x0 + 1, x1) if g[y][x] != bg}
    if not content:
        return None
    for k in range(1, 6):
        for oy in range(y0 + 1, y1):
            for ox in range(x0 + 1, x1):
                place = {}
                for a, b, v in tc:
                    for i in range(k):
                        for j in range(k):
                            place[(oy + a * k + i, ox + b * k + j)] = v
                if not all(inside(y, x) for y, x in place):
                    continue
                if all(place.get(p) == v for p, v in content.items()):
                    out = [[bg] * (x1 - x0 + 1) for _ in range(y1 - y0 + 1)]
                    for (y, x), v in place.items():
                        out[y - y0][x - x0] = v
                    for yy, xx in ((y0, x0), (y0, x1), (y1, x0), (y1, x1)):
                        out[yy - y0][xx - x0] = fc
                    return G(out)
    return None


def seed_stripes(g):
    """Two seed cells of different colours start alternating full lines across the grid: lines run
    along the shorter side, and repeat forward with period twice the seeds' distance."""
    bg = bg_of(g)
    h, w = shape(g)
    pts = [(y, x, g[y][x]) for y in range(h) for x in range(w) if g[y][x] != bg]
    if len(pts) != 2 or pts[0][2] == pts[1][2]:
        return None
    vertical = w >= h          # lines are columns when the grid is wide
    (y1, x1, c1), (y2, x2, c2) = sorted(pts, key=lambda p: (p[1], p[0]) if vertical else (p[0], p[1]))
    a, b = (x1, x2) if vertical else (y1, y2)
    d = b - a
    if d <= 0:
        return None
    m = [[bg] * w for _ in range(h)]
    n = w if vertical else h
    k = 0
    while a + k * 2 * d < n:
        for pos, c in ((a + k * 2 * d, c1), (b + k * 2 * d, c2)):
            if pos < n:
                for i in range(h if vertical else w):
                    if vertical:
                        m[i][pos] = c
                    else:
                        m[pos][i] = c
        k += 1
    return G(m)


def scale_to_frame(g):
    """A hollow rectangular frame and one other object: the object is scaled by the integer factor that
    makes it fill the frame's interior, and the framed rectangle is the output."""
    bg = bg_of(g)
    obs = objects(g, bg, True, False)
    frames = []
    for o in obs:
        if o.h >= 3 and o.w >= 3 and o.size == 2 * (o.h + o.w) - 4 and \
                all((y in (o.y0, o.y1 - 1) or x in (o.x0, o.x1 - 1)) for y, x in o.pts):
            frames.append(o)
    if len(frames) != 1:
        return None
    f = frames[0]
    others = [o for o in objects(g, bg, True, True) if not (set(o.pts) & set(f.pts))]
    if len(others) != 1:
        return None
    t = others[0]
    ih, iw = f.h - 2, f.w - 2
    if ih % t.h or iw % t.w or ih // t.h != iw // t.w:
        return None
    k = ih // t.h
    out = [[g[y][x] if (y, x) in set(f.pts) else bg for x in range(f.x0, f.x1)] for y in range(f.y0, f.y1)]
    for y in range(t.h):
        for x in range(t.w):
            v = g[t.y0 + y][t.x0 + x]
            if v == bg:
                continue
            for i in range(k):
                for j in range(k):
                    out[1 + y * k + i][1 + x * k + j] = v
    return G(out)


def marker_move(g, away, step):
    """Objects carrying one cell of a minority colour (a marker) move in the direction the marker points
    (from the object's centre to the marker, or away): by one cell, by the object's own extent, or until
    the border or another object. The marker is absorbed (takes the object's main colour)."""
    bg = bg_of(g)
    h, w = shape(g)
    obs = objects(g, bg, True, True)
    if not obs or len(obs) > 20:
        return None
    m = [list(r) for r in g]
    plans = []
    for o in obs:
        cs = o.colors.most_common()
        if len(cs) != 2 or cs[1][1] != 1:
            continue
        mc, main = cs[1][0], cs[0][0]
        my, mx = [(y, x) for y, x in o.pts if g[y][x] == mc][0]
        cy = sum(y for y, x in o.pts) / o.size
        cx = sum(x for y, x in o.pts) / o.size
        dy = (my > cy + 0.01) - (my < cy - 0.01)
        dx = (mx > cx + 0.01) - (mx < cx - 0.01)
        if away:
            dy, dx = -dy, -dx
        if not (dy or dx):
            continue
        plans.append((o, main, dy, dx))
    if not plans:
        return None
    for o, main, dy, dx in plans:
        for y, x in o.pts:
            m[y][x] = bg
    for o, main, dy, dx in plans:
        if step == "one":
            k = 1
        elif step == "extent":
            k = max(o.h if dy else 0, o.w if dx else 0)
        else:
            k = 0
            while all(0 <= y + (k + 1) * dy < h and 0 <= x + (k + 1) * dx < w and m[y + (k + 1) * dy][x + (k + 1) * dx] == bg
                      for y, x in o.pts):
                k += 1
        for y, x in o.pts:
            a, b = y + k * dy, x + k * dx
            if not (0 <= a < h and 0 <= b < w):
                return None
            m[a][b] = main
    return G(m)


def mirror_copy_largest(g, side, pick="big"):
    """The largest object gets a mirrored copy right next to it on one side (l, r, u, d)."""
    bg = bg_of(g)
    h, w = shape(g)
    obs = objects(g, bg, True, False)
    if not obs:
        return None
    o = max(obs, key=lambda o: o.size) if pick == "big" else min(obs, key=lambda o: (o.y0, o.x0))
    m = [list(r) for r in g]
    for y, x in o.pts:
        if side == "r":
            a, b = y, 2 * o.x1 - 1 - x
        elif side == "l":
            a, b = y, 2 * o.x0 - 1 - x
        elif side == "d":
            a, b = 2 * o.y1 - 1 - y, x
        else:
            a, b = 2 * o.y0 - 1 - y, x
        if not (0 <= a < h and 0 <= b < w):
            return None
        m[a][b] = g[y][x]
    return G(m)


def recolor_rank(g, rank):
    """Every non-background cell takes the rank-th most common non-background colour (ties: none)."""
    bg = bg_of(g)
    cs = [(n, c) for c, n in counts(g).most_common() if c != bg]
    if len(cs) < 2:
        return None
    ns = [n for n, c in cs]
    i = rank if rank >= 0 else len(cs) + rank
    if ns.count(ns[i]) > 1:
        return None
    c = cs[i][1]
    return tuple(tuple(c if v != bg else v for v in r) for r in g)


def remove_color(g, rank):
    bg = bg_of(g)
    cs = [c for c, n in counts(g).most_common() if c != bg]
    if not cs or rank >= len(cs) or -rank > len(cs):
        return None
    c = cs[rank]
    return tuple(tuple(bg if v == c else v for v in r) for r in g)


def denoise_small(g):
    bg = bg_of(g)
    m = [list(r) for r in g]
    ch = False
    for o in objects(g, bg, False, False):
        if o.size <= 2:
            for y, x in o.pts:
                m[y][x] = bg
            ch = True
    return G(m)


def keep_largest(g):
    bg = bg_of(g)
    obs = objects(g, bg, True, True)
    if len(obs) < 2:
        return None
    o = max(obs, key=lambda o: o.size)
    m = [[bg] * len(g[0]) for _ in g]
    for y, x in o.pts:
        m[y][x] = g[y][x]
    return G(m)


def extend_lines(g, d):
    """Every non-bg cell shoots a ray (d: 0 down,1 up,2 right,3 left,4 both v,5 both h,6 cross) over bg."""
    bg = bg_of(g)
    h, w = shape(g)
    m = [list(r) for r in g]
    dirs = {0: [(1, 0)], 1: [(-1, 0)], 2: [(0, 1)], 3: [(0, -1)], 4: [(1, 0), (-1, 0)], 5: [(0, 1), (0, -1)],
            6: [(1, 0), (-1, 0), (0, 1), (0, -1)], 7: [(1, 1), (-1, -1), (1, -1), (-1, 1)],
            8: [(1, 1)], 9: [(-1, -1)], 10: [(1, -1)], 11: [(-1, 1)]}[d]
    pts = [(y, x) for y in range(h) for x in range(w) if g[y][x] != bg]
    if len(pts) > 40:
        return None
    for y, x in pts:
        for dy, dx in dirs:
            a, b = y + dy, x + dx
            while 0 <= a < h and 0 <= b < w:
                if g[a][b] == bg and m[a][b] == bg:
                    m[a][b] = g[y][x]
                a += dy
                b += dx
    return G(m)


def kron_self(g, inv=False):
    bg = bg_of(g)
    h, w = shape(g)
    if h * h > 30 or w * w > 30:
        return None
    return tuple(tuple((g[y][x] if (g[Y][X] != bg) != inv else bg) for X in range(w) for x in range(w))
                 for Y in range(h) for y in range(h))


def most_color_1x1(g):
    bg = bg_of(g)
    c = [c for c, n in counts(g).most_common() if c != bg]
    return ((c[0],),) if c else None


def least_color_1x1(g):
    bg = bg_of(g)
    c = [c for c, n in counts(g).most_common() if c != bg]
    return ((c[-1],),) if c else None


def panel_op(g, op, autobg=False):
    p = panels(g)
    if not p:
        # try halves without separators
        h, w = shape(g)
        if w % 2 == 0 and w >= h:
            ps = [tuple(r[: w // 2] for r in g), tuple(r[w // 2:] for r in g)]
        elif h % 2 == 0:
            ps = [g[: h // 2], g[h // 2:]]
        else:
            return None
    else:
        c, grid2 = p
        ps = [x for row in grid2 for x in row]
    if len(ps) < 2 or len({shape(x) for x in ps}) != 1:
        return None
    a, b = ps[0], ps[1]
    bga, bgb = 0, 0
    if autobg:
        allc = Counter(v for x in ps for r in x for v in r)
        bga = bgb = allc.most_common(1)[0][0]
    hh, ww = shape(a)
    if op == "and":
        f = lambda u, v: PH if u != bga and v != bgb else 0
    elif op == "or":
        f = lambda u, v: PH if u != bga or v != bgb else 0
    elif op == "xor":
        f = lambda u, v: PH if (u != bga) != (v != bgb) else 0
    elif op == "nor":
        f = lambda u, v: PH if u == bga and v == bgb else 0
    elif op == "anotb":
        f = lambda u, v: PH if u != bga and v == bgb else 0
    elif op == "bnota":
        f = lambda u, v: PH if v != bgb and u == bga else 0
    elif op == "over":  # overlay all panels, later panels on top
        out = [list(r) for r in ps[0]]
        for q in ps[1:]:
            for y in range(hh):
                for x in range(ww):
                    if q[y][x] != bga:
                        out[y][x] = q[y][x]
        return G(out)
    elif op == "under":
        out = [list(r) for r in ps[-1]]
        for q in ps[-2::-1]:
            for y in range(hh):
                for x in range(ww):
                    if q[y][x] != bga:
                        out[y][x] = q[y][x]
        return G(out)
    else:
        return None
    return tuple(tuple(f(a[y][x], b[y][x]) for x in range(ww)) for y in range(hh))


def panel_pick(g, kind):
    p = panels(g)
    if not p:
        return None
    c, grid2 = p
    ps = [x for row in grid2 for x in row]
    if len(ps) < 2:
        return None
    def nb(x):
        return sum(v != 0 and v != c for r in x for v in r)
    def ncol(x):
        return len({v for r in x for v in r})
    if kind == "most":
        k = nb
        rev = True
    elif kind == "least":
        k = nb
        rev = False
    elif kind == "mostcol":
        k, rev = ncol, True
    elif kind == "leastcol":
        k, rev = ncol, False
    elif kind == "unique":
        cnt = Counter(ps)
        u = [x for x in ps if cnt[x] == 1]
        return u[0] if len(u) == 1 else None
    elif kind == "common":
        cnt = Counter(ps).most_common()
        return cnt[0][0] if len(cnt) > 1 and cnt[0][1] > cnt[1][1] else None
    else:
        return None
    s = sorted(ps, key=k, reverse=rev)
    if k(s[0]) == k(s[1]):
        return None
    return s[0]


def panel_keymask(g, inv=False):
    """The largest panel is a mask; the smallest non-empty panel is a colour key scaled up to the mask's
    size; output = key colour where the mask is set (inv: key scaled down onto the mask's cells)."""
    p = panels(g)
    if not p:
        return None
    sep, grid2 = p
    ps = [x for row in grid2 for x in row]
    nonempty = [x for x in ps if any(v not in (0, sep) for r in x for v in r)]
    if len(nonempty) < 2:
        return None
    big = max(nonempty, key=lambda x: len(x) * len(x[0]))
    small = min(nonempty, key=lambda x: len(x) * len(x[0]))
    H, W = shape(big)
    h, w = shape(small)
    if big is small or H % h or W % w:
        return None
    ky, kx = H // h, W // w
    return tuple(tuple(small[y // ky][x // kx] if big[y][x] not in (0, sep) else 0 for x in range(W)) for y in range(H))


def kron_halves(g):
    """Two halves (or two panels): the single-colour one is a stencil; every cell of the other half becomes
    a copy of the stencil in that cell's colour."""
    h, w = shape(g)
    p = panels(g)
    if w == 2 * h:
        A, B = tuple(r[:h] for r in g), tuple(r[h:] for r in g)
    elif h == 2 * w:
        A, B = g[:w], g[w:]
    elif p and len([x for row in p[1] for x in row]) == 2:
        A, B = [x for row in p[1] for x in row]
    else:
        return None
    if shape(A) != shape(B):
        return None
    ca = {v for r in A for v in r} - {0}
    cb = {v for r in B for v in r} - {0}
    if len(ca) == 1 and len(cb) > 1:
        M, C = A, B
    elif len(cb) == 1 and len(ca) > 1:
        M, C = B, A
    else:
        return None
    k = len(M)
    if k * len(C) > 30 or k * len(C[0]) > 30:
        return None
    return tuple(tuple(C[Y][X] if M[y][x] else 0 for X in range(len(C[0])) for x in range(len(M[0])))
                 for Y in range(len(C)) for y in range(k))


def center_in_frame(g, mover_rank, frame_rank):
    """Move all cells of one colour so their bbox is centred in the bbox of another colour."""
    bg = bg_of(g)
    cs = [c for c, n in counts(g).most_common() if c != bg]
    if len(cs) < 2:
        return None
    mc, fc = cs[mover_rank], cs[frame_rank]
    if mc == fc:
        return None
    from .g import bbox
    mp = [(y, x) for y, r in enumerate(g) for x, v in enumerate(r) if v == mc]
    fp = [(y, x) for y, r in enumerate(g) for x, v in enumerate(r) if v == fc]
    a0, b0, a1, b1 = bbox(mp)
    c0, d0, c1, d1 = bbox(fp)
    dy2 = (c0 + c1) - (a0 + a1)
    dx2 = (d0 + d1) - (b0 + b1)
    if dy2 % 2 or dx2 % 2:
        return None
    dy, dx = dy2 // 2, dx2 // 2
    h, w = shape(g)
    m = [list(r) for r in g]
    for y, x in mp:
        m[y][x] = bg
    for y, x in mp:
        if not (0 <= y + dy < h and 0 <= x + dx < w):
            return None
        m[y + dy][x + dx] = mc
    return G(m)


def midpoint_mark(g, plus):
    bg = bg_of(g)
    h, w = shape(g)
    by = {}
    for y in range(h):
        for x in range(w):
            if g[y][x] != bg:
                by.setdefault(g[y][x], []).append((y, x))
    m = [list(r) for r in g]
    ch = False
    for c, l in by.items():
        if len(l) != 2:
            continue
        (y0, x0), (y1, x1) = l
        if (y0 + y1) % 2 or (x0 + x1) % 2:
            continue
        cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
        for a, b in [(0, 0)] + ([(1, 0), (-1, 0), (0, 1), (0, -1)] if plus else []):
            if 0 <= cy + a < h and 0 <= cx + b < w and m[cy + a][cx + b] == bg:
                m[cy + a][cx + b] = PH
                ch = True
    return G(m) if ch else None


def corner_rays(g, inside):
    """Objects filling a 2x2 box but one cell shoot a diagonal ray out of the missing corner
    (inside=True: the ray starts at the missing cell itself)."""
    bg = bg_of(g)
    h, w = shape(g)
    m = [list(r) for r in g]
    ch = False
    for o in objects(g, bg, False, False):
        if (o.h, o.w) != (2, 2) or o.size != 3:
            continue
        pts = set(o.pts)
        miss = [(y, x) for y in range(o.y0, o.y1) for x in range(o.x0, o.x1) if (y, x) not in pts][0]
        dy = -1 if miss[0] == o.y0 else 1
        dx = -1 if miss[1] == o.x0 else 1
        y, x = miss if inside else (miss[0] + dy, miss[1] + dx)
        while 0 <= y < h and 0 <= x < w:
            if m[y][x] == bg:
                m[y][x] = o.color
                ch = True
            y += dy
            x += dx
    return G(m) if ch else None


def roll(g, dy, dx):
    h, w = shape(g)
    return tuple(tuple(g[(y - dy) % h][(x - dx) % w] for x in range(w)) for y in range(h))


def project_centres(g, side):
    """Mark the border cell (bottom/top/left/right) in line with each object's centre with the placeholder."""
    bg = bg_of(g)
    h, w = shape(g)
    m = [list(r) for r in g]
    ch = False
    for o in objects(g, bg, True, False):
        if side in (0, 1):
            if (o.x0 + o.x1 - 1) % 2:
                continue
            x = (o.x0 + o.x1 - 1) // 2
            y = h - 1 if side == 0 else 0
        else:
            if (o.y0 + o.y1 - 1) % 2:
                continue
            y = (o.y0 + o.y1 - 1) // 2
            x = w - 1 if side == 2 else 0
        if m[y][x] == bg:
            m[y][x] = PH
            ch = True
    return G(m) if ch else None


def _clusters(vals):
    """Group sorted interval (lo, hi) pairs into overlapping clusters; returns cluster index per value."""
    order = sorted(set(vals))
    groups = []
    for lo, hi in order:
        if groups and lo <= groups[-1][1]:
            groups[-1][1] = max(groups[-1][1], hi)
        else:
            groups.append([lo, hi])
    def idx(v):
        for i, (a, b) in enumerate(groups):
            if a <= v[0] <= b:
                return i
        return None
    return idx, len(groups)


def obj_layout_grid(g, multi):
    """Each object becomes one cell (its main colour) of a small grid that keeps the objects' row/column layout."""
    bg = bg_of(g)
    obs = objects(g, bg, True, multi)
    if len(obs) < 2 or len(obs) > 30:
        return None
    ry, R = _clusters([(o.y0, o.y1 - 1) for o in obs])
    rx, C = _clusters([(o.x0, o.x1 - 1) for o in obs])
    if R * C > 30 * 30 or R > 30 or C > 30:
        return None
    m = [[bg] * C for _ in range(R)]
    for o in obs:
        i, j = ry((o.y0, o.y1 - 1)), rx((o.x0, o.x1 - 1))
        if m[i][j] != bg:
            return None
        m[i][j] = o.color
    return G(m)


def majority3(g):
    """Each cell becomes the strict majority colour of its 3x3 neighbourhood (if any)."""
    h, w = shape(g)
    out = []
    for y in range(h):
        row = []
        for x in range(w):
            c = Counter(g[a][b] for a in range(max(0, y - 1), min(h, y + 2)) for b in range(max(0, x - 1), min(w, x + 2)))
            v, n = c.most_common(1)[0]
            row.append(v if 2 * n > sum(c.values()) else g[y][x])
        out.append(tuple(row))
    return tuple(out)


def invert_bg(g):
    bg = bg_of(g)
    cs = [c for c, n in counts(g).most_common() if c != bg]
    if not cs:
        return None
    c = cs[0]
    return tuple(tuple(c if v == bg else (bg if v == c else v) for v in r) for r in g)


def overlay_objects(g, anchor):
    """Stack all objects into one small grid: same-size crops overlaid, or (anchor) aligned on the cell of
    the least common colour that each object contains."""
    bg = bg_of(g)
    obs = objects(g, bg, True, True)
    if len(obs) < 2 or len(obs) > 12:
        return None
    if not anchor:
        sizes = {(o.h, o.w) for o in obs}
        if len(sizes) != 1:
            return None
        h, w = sizes.pop()
        m = [[bg] * w for _ in range(h)]
        for o in obs:
            for y, x in o.pts:
                m[y - o.y0][x - o.x0] = g[y][x]
        return G(m)
    common = None
    for o in obs:
        once = {c for c, n in o.colors.items() if n == 1}
        common = once if common is None else common & once
    if not common or len(common) != 1:
        return None
    ac = common.pop()
    offs = []
    for o in obs:
        a = [(y, x) for y, x in o.pts if g[y][x] == ac]
        if len(a) != 1:
            return None
        offs.append((o, a[0]))
    rel = [(y - ay, x - ax, g[y][x]) for o, (ay, ax) in offs for y, x in o.pts]
    y0 = min(r[0] for r in rel)
    x0 = min(r[1] for r in rel)
    H = max(r[0] for r in rel) - y0 + 1
    W = max(r[1] for r in rel) - x0 + 1
    if H > 30 or W > 30:
        return None
    m = [[bg] * W for _ in range(H)]
    for dy, dx, v in rel:
        m[dy - y0][dx - x0] = v
    return G(m)


def border1(g):
    h, w = shape(g)
    m = [list(r) for r in g]
    for y in range(h):
        for x in range(w):
            if y in (0, h - 1) or x in (0, w - 1):
                m[y][x] = PH
    return G(m)


def inner(g):
    h, w = shape(g)
    if h < 3 or w < 3:
        return None
    return tuple(r[1:-1] for r in g[1:-1])


def color_count_bar(g):
    """1 x n row listing non-bg colours by decreasing frequency."""
    bg = bg_of(g)
    cs = [c for c, n in counts(g).most_common() if c != bg]
    return (tuple(cs),) if cs else None


def holes_fill_objects(g):
    """Fill holes inside each object (bg cells enclosed by one object) with placeholder."""
    return fill_enclosed(g)


def connect_same(g):
    """Draw straight lines between pairs of same-coloured cells in the same row or column."""
    bg = bg_of(g)
    h, w = shape(g)
    m = [list(r) for r in g]
    ch = False
    for y in range(h):
        xs = {}
        for x in range(w):
            if g[y][x] != bg:
                xs.setdefault(g[y][x], []).append(x)
        for c, l in xs.items():
            if len(l) >= 2:
                for x in range(l[0], l[-1] + 1):
                    if m[y][x] == bg:
                        m[y][x] = c
                        ch = True
    for x in range(w):
        ys = {}
        for y in range(h):
            if g[y][x] != bg:
                ys.setdefault(g[y][x], []).append(y)
        for c, l in ys.items():
            if len(l) >= 2:
                for y in range(l[0], l[-1] + 1):
                    if m[y][x] == bg:
                        m[y][x] = c
                        ch = True
    return G(m)


def connect_general(g, diag, ph, over=False):
    """Join every pair of same-coloured cells that share a row, column (or diagonal) with a line,
    in their colour or the placeholder. Only consecutive cells along a line are joined."""
    bg = bg_of(g)
    h, w = shape(g)
    m = [list(r) for r in g]
    pts = [(y, x) for y in range(h) for x in range(w) if g[y][x] != bg]
    if len(pts) > 60:
        return None
    by = {}
    for y, x in pts:
        by.setdefault(g[y][x], []).append((y, x))
    dirs = [(0, 1), (1, 0)] + ([(1, 1), (1, -1)] if diag else [])
    for c, l in by.items():
        s = set(l)
        for y, x in l:
            for dy, dx in dirs:
                a, b = y + dy, x + dx
                path = []
                while 0 <= a < h and 0 <= b < w:
                    if (a, b) in s:
                        for p, q in path:
                            if over or m[p][q] == bg:
                                m[p][q] = PH if ph else c
                        break
                    if g[a][b] != bg and not over:
                        break
                    path.append((a, b))
                    a += dy
                    b += dx
    return G(m)


def lpath(g, vfirst):
    """Path of placeholder cells between the two least common colours' single cells."""
    bg = bg_of(g)
    cs = [c for c, n in counts(g).most_common() if c != bg and n == 1]
    if len(cs) != 2:
        return None
    (y0, x0), (y1, x1) = [next((y, x) for y, r in enumerate(g) for x, v in enumerate(r) if v == c) for c in sorted(cs)]
    m = [list(r) for r in g]
    def put(y, x):
        if m[y][x] == bg:
            m[y][x] = PH
    if vfirst:
        for y in range(min(y0, y1), max(y0, y1) + 1):
            put(y, x0)
        for x in range(min(x0, x1), max(x0, x1) + 1):
            put(y1, x)
    else:
        for x in range(min(x0, x1), max(x0, x1) + 1):
            put(y0, x)
        for y in range(min(y0, y1), max(y0, y1) + 1):
            put(y, x1)
    return G(m)


def fill_color_bbox(g, ph):
    """Every colour with at least two cells fills its bounding box (bg cells only)."""
    bg = bg_of(g)
    by = {}
    for y, r in enumerate(g):
        for x, v in enumerate(r):
            if v != bg:
                by.setdefault(v, []).append((y, x))
    m = [list(r) for r in g]
    for c, l in by.items():
        if len(l) < 2:
            continue
        ys = [p[0] for p in l]
        xs = [p[1] for p in l]
        for y in range(min(ys), max(ys) + 1):
            for x in range(min(xs), max(xs) + 1):
                if m[y][x] == bg:
                    m[y][x] = PH if ph else c
    return G(m)


def largest_empty_rect(g):
    bg = bg_of(g)
    h, w = shape(g)
    hist = [0] * w
    best = (0, None)
    for y in range(h):
        for x in range(w):
            hist[x] = hist[x] + 1 if g[y][x] == bg else 0
        for x0 in range(w):
            mn = 31
            for x1 in range(x0, w):
                mn = min(mn, hist[x1])
                if mn == 0:
                    break
                a = mn * (x1 - x0 + 1)
                if a > best[0]:
                    best = (a, (y - mn + 1, x0, y + 1, x1 + 1))
    if not best[1]:
        return None
    y0, x0, y1, x1 = best[1]
    return tuple(tuple(PH if y0 <= y < y1 and x0 <= x < x1 else v for x, v in enumerate(r)) for y, r in enumerate(g))


def histogram(g, sort_desc=True):
    bg = bg_of(g)
    c = [(n, v) for v, n in counts(g).items() if v != bg]
    if not c or max(n for n, v in c) > 30 or len(c) > 30:
        return None
    c.sort(key=lambda t: (-t[0], t[1]) if sort_desc else (t[0], t[1]))
    H = max(n for n, v in c)
    return tuple(tuple(v if y < n else bg for n, v in c) for y in range(H))


def row_majority(g):
    return tuple((Counter(r).most_common(1)[0][0],) * len(r) for r in g)


def stripe_majority(g):
    a = row_majority(g)
    b = T(row_majority(T(g)))
    da = sum(x != y for r, s in zip(a, g) for x, y in zip(r, s))
    db = sum(x != y for r, s in zip(b, g) for x, y in zip(r, s))
    return a if da <= db else b


def bounce_ray(g, dx0):
    """Every single non-bg cell travels diagonally upward (dx0 = +1 right / -1 left), reflecting off the
    side walls, painting its colour on background cells until the top edge."""
    bg = bg_of(g)
    h, w = shape(g)
    obs = [o for o in objects(g, bg, True, True) if o.size == 1]
    if not obs or len(obs) > 4 or w < 2:
        return None
    m = [list(r) for r in g]
    for o in obs:
        (y, x), = o.pts
        c = g[y][x]
        dx = dx0
        while y > 0:
            y -= 1
            if not 0 <= x + dx < w:
                dx = -dx
            x += dx
            if m[y][x] == bg:
                m[y][x] = c
    return G(m)


def extend_lattice(g, mode):
    """Continue the content's pattern over the rest of the grid using the smallest consistent lattice."""
    from .families import _period_fill
    bg = bg_of(g)
    bb = nonbg_bbox(g, bg)
    if not bb:
        return None
    y0, x0, y1, x1 = bb
    if mode == "right":
        unk = lambda y, x: x >= x1
    elif mode == "down":
        unk = lambda y, x: y >= y1
    elif mode == "left":
        unk = lambda y, x: x < x0
    elif mode == "up":
        unk = lambda y, x: y < y0
    else:
        unk = lambda y, x: not (y0 <= y < y1 and x0 <= x < x1)
    if not any(unk(y, x) for y in range(len(g)) for x in range(len(g[0]))):
        return None
    return _period_fill(g, unk)


def halo(g, diag):
    """Background cells next to any non-background cell get a second placeholder (11)."""
    bg = bg_of(g)
    h, w = shape(g)
    nb = [(-1, 0), (1, 0), (0, -1), (0, 1)] + ([(-1, -1), (-1, 1), (1, -1), (1, 1)] if diag else [])
    m = [list(r) for r in g]
    for y in range(h):
        for x in range(w):
            if g[y][x] == bg and any(0 <= y + a < h and 0 <= x + b < w and g[y + a][x + b] not in (bg, PH) for a, b in nb):
                m[y][x] = 11
    return G(m)


def embed(g, k, corner):
    h, w = shape(g)
    H, W = h * k, w * k
    if H > 30 or W > 30:
        return None
    bg = bg_of(g)
    oy = 0 if corner in (0, 1) else H - h
    ox = 0 if corner in (0, 2) else W - w
    return tuple(tuple(g[y - oy][x - ox] if oy <= y < oy + h and ox <= x < ox + w else bg for x in range(W)) for y in range(H))


def row_analogy(g):
    """Rows that start like the fullest row, under a consistent colour renaming, are completed with it."""
    bg = bg_of(g)
    full_rows = [r for r in g if all(v != bg for v in r)]
    if not full_rows:
        return None
    tpl = full_rows[0]
    m = []
    ch = False
    for r in g:
        if r in full_rows or all(v == bg for v in r):
            m.append(r)
            continue
        mp = {}
        good = True
        for a, b in zip(tpl, r):
            if b == bg:
                continue
            if mp.setdefault(a, b) != b:
                good = False
                break
        if good and len(set(mp.values())) == len(mp) and all(a in mp for a in tpl):
            m.append(tuple(mp[a] for a in tpl))
            ch = True
        else:
            m.append(r)
    return tuple(m) if ch else None


def _row_period(g):
    bg = bg_of(g)
    out = []
    ch = False
    for r in g:
        idx = [i for i, v in enumerate(r) if v != bg]
        if len(idx) >= 2 and idx[-1] - idx[0] + 1 == len(idx):
            a, n = idx[0], len(idx)
            out.append(tuple(r[a + (i - a) % n] for i in range(len(r))))
            ch = True
        else:
            out.append(r)
    return tuple(out), ch


def line_period(g):
    """Contiguous runs (length >= 2) in rows and columns repeat periodically along their whole line."""
    a, c1 = _row_period(g)
    b, c2 = _row_period(T(g))
    if not (c1 or c2):
        return None
    b = T(b)
    bg = bg_of(g)
    return tuple(tuple(x if x != bg else y for x, y in zip(ra, rb)) for ra, rb in zip(a, b))


def corner_rects(g):
    """Four same-coloured single cells at the corners of a rectangle: fill its strict interior with the placeholder."""
    bg = bg_of(g)
    h, w = shape(g)
    pts = {}
    for y in range(h):
        for x in range(w):
            if g[y][x] != bg:
                pts.setdefault(g[y][x], set()).add((y, x))
    m = [list(r) for r in g]
    ch = False
    for c, s in pts.items():
        if len(s) > 40:
            continue
        for (y0, x0) in s:
            for (y1, x1) in s:
                if y1 > y0 + 1 and x1 > x0 + 1 and (y0, x1) in s and (y1, x0) in s:
                    for y in range(y0 + 1, y1):
                        for x in range(x0 + 1, x1):
                            if m[y][x] == bg:
                                m[y][x] = PH
                                ch = True
    return G(m) if ch else None


def ray_alt(g, d):
    bg = bg_of(g)
    h, w = shape(g)
    dy, dx = ((0, 1), (1, 0), (0, -1), (-1, 0))[d]
    pts = [(y, x) for y in range(h) for x in range(w) if g[y][x] != bg]
    if not pts or len(pts) > 30:
        return None
    m = [list(r) for r in g]
    for y, x in pts:
        k, a, b = 1, y + dy, x + dx
        while 0 <= a < h and 0 <= b < w and g[a][b] == bg:
            m[a][b] = PH if k % 2 else g[y][x]
            k += 1
            a += dy
            b += dx
    return G(m)


def transpose_colors_swap(g):
    """Swap the two most common non-bg colours."""
    bg = bg_of(g)
    cs = [c for c, n in counts(g).most_common() if c != bg]
    if len(cs) < 2:
        return None
    a, b = cs[0], cs[1]
    return recolor(g, {a: b, b: a})


def unique_rows(g):
    seen = []
    for r in g:
        if r not in seen:
            seen.append(r)
    return tuple(seen)


def unique_cols(g):
    return T(unique_rows(T(g)))


def sort_rows_by_count(g):
    bg = bg_of(g)
    return tuple(sorted(g, key=lambda r: sum(v != bg for v in r)))


def sort_cols_by_count(g):
    return T(sort_rows_by_count(T(g)))


def fill_empty_squares(g, k):
    bg = bg_of(g)
    h, w = shape(g)
    m = [list(r) for r in g]
    ch = False
    for y in range(h - k + 1):
        for x in range(w - k + 1):
            if all(g[y + a][x + b] == bg for a in range(k) for b in range(k)):
                for a in range(k):
                    for b in range(k):
                        m[y + a][x + b] = PH
                ch = True
    return G(m)


def keep_blocks(g):
    """Keep only cells that belong to a 2x2 block of one non-bg colour."""
    bg = bg_of(g)
    h, w = shape(g)
    keep = set()
    for y in range(h - 1):
        for x in range(w - 1):
            v = g[y][x]
            if v != bg and g[y + 1][x] == v and g[y][x + 1] == v and g[y + 1][x + 1] == v:
                keep |= {(y, x), (y + 1, x), (y, x + 1), (y + 1, x + 1)}
    if not keep:
        return None
    return tuple(tuple(g[y][x] if (y, x) in keep else bg for x in range(w)) for y in range(h))


def denoise_diag1(g):
    bg = bg_of(g)
    m = [list(r) for r in g]
    ch = False
    for o in objects(g, bg, True, True):
        if o.size == 1:
            for y, x in o.pts:
                m[y][x] = bg
            ch = True
    return G(m)


_RECT = {}


def crop_mono_rect(g):
    """Crop the largest rectangle (area >= 9) that is at least 85% one colour, other than the grid itself."""
    if g in _RECT:
        return _RECT[g]
    h, w = shape(g)
    best = None
    c_all = counts(g)
    for c, n in c_all.most_common(4):
        P = [[0] * (w + 1) for _ in range(h + 1)]
        for y in range(h):
            row = g[y]
            acc = 0
            for x in range(w):
                acc += row[x] == c
                P[y + 1][x + 1] = P[y][x + 1] + acc
        for y0 in range(h):
            for y1 in range(y0 + 3, h + 1):
                hh = y1 - y0
                if best and hh * w <= best[0]:
                    continue
                for x0 in range(w):
                    for x1 in range(w, x0 + 2, -1):
                        a = hh * (x1 - x0)
                        if best and a <= best[0]:
                            break
                        if (y0, x0, y1, x1) == (0, 0, h, w):
                            continue
                        k = P[y1][x1] - P[y0][x1] - P[y1][x0] + P[y0][x0]
                        if k >= 0.85 * a:
                            def cnt(a0, b0, a1, b1):
                                return P[a1][b1] - P[a0][b1] - P[a1][b0] + P[a0][b0]
                            ww = x1 - x0
                            if (cnt(y0, x0, y0 + 1, x1) >= 0.7 * ww and cnt(y1 - 1, x0, y1, x1) >= 0.7 * ww
                                    and cnt(y0, x0, y1, x0 + 1) >= 0.7 * hh and cnt(y0, x1 - 1, y1, x1) >= 0.7 * hh):
                                best = (a, y0, x0, y1, x1)
                                break
    r = crop(g, *best[1:]) if best and best[0] >= 9 else None
    if len(_RECT) > 500:
        _RECT.clear()
    _RECT[g] = r
    return r


def shear(g, d):
    h, w = shape(g)
    if w + h - 1 > 30:
        return None
    rows = []
    for i, r in enumerate(g):
        k = i if d == 0 else h - 1 - i
        rows.append((0,) * (h - 1 - k) + r + (0,) * k)
    return tuple(rows)


def keep_top_colors(g, k):
    cs = [c for c, n in counts(g).most_common()]
    if len(cs) <= k:
        return None
    keep = set(cs[:k])
    return tuple(tuple(v if v in keep else PH for v in r) for r in g)


def fill_rooms(g):
    """Rooms are 4-connected areas not of the wall colour (most common non-bg colour); a room whose
    non-bg cells share one marker colour is filled with it."""
    bg = bg_of(g)
    cs = [c for c, n in counts(g).most_common() if c != bg]
    if len(cs) < 2:
        return None
    wall = cs[0]
    h, w = shape(g)
    mask = tuple(tuple(1 if v != wall else 0 for v in r) for r in g)
    m = [list(r) for r in g]
    ch = False
    for pts in components(mask, 0, False, True):
        marks = {g[y][x] for y, x in pts if g[y][x] != bg}
        if len(marks) == 1:
            c = marks.pop()
            for y, x in pts:
                if m[y][x] == bg:
                    m[y][x] = c
                    ch = True
    return G(m)


def _sym_images(Y, X, kind):
    if kind == 0:
        return [(Y, -X)]
    if kind == 1:
        return [(-Y, X)]
    if kind == 2:
        return [(Y, -X), (-Y, X), (-Y, -X)]
    if kind == 4:
        return [(X, -Y), (-Y, -X), (-X, Y)]
    return [(Y, -X), (-Y, X), (-Y, -X), (X, Y), (-X, -Y), (X, -Y), (-X, Y)]


def sym_best(g, kind, ph=False):
    """Complete a symmetry about the centre (searched near the content centre) that has no conflicts
    and the most agreeing cell pairs."""
    bg = bg_of(g)
    pts = [(y, x) for y, r in enumerate(g) for x, v in enumerate(r) if v != bg]
    if not pts or len(pts) > 300:
        return None
    h, w = shape(g)
    ys = [p[0] for p in pts]
    xs = [p[1] for p in pts]
    cy0, cx0 = min(ys) + max(ys), min(xs) + max(xs)
    best = None
    for sy in range(cy0 - 6, cy0 + 7):
        for sx in range(cx0 - 6, cx0 + 7):
            good = 0
            bad = False
            for y, x in pts:
                for a, b in _sym_images(2 * y - sy, 2 * x - sx, kind):
                    if (a + sy) % 2 or (b + sx) % 2:
                        continue
                    p, q = (a + sy) // 2, (b + sx) // 2
                    if 0 <= p < h and 0 <= q < w and g[p][q] != bg:
                        if g[p][q] != g[y][x]:
                            bad = True
                            break
                        good += 1
                if bad:
                    break
            if not bad and (best is None or good > best[0]):
                best = (good, sy, sx)
    if not best or best[0] < len(pts) // 2:
        return None
    _, sy, sx = best
    m = [list(r) for r in g]
    for y, x in pts:
        for a, b in _sym_images(2 * y - sy, 2 * x - sx, kind):
            if (a + sy) % 2 or (b + sx) % 2:
                continue
            p, q = (a + sy) // 2, (b + sx) // 2
            if 0 <= p < h and 0 <= q < w and m[p][q] == bg:
                m[p][q] = PH if ph else g[y][x]
    return G(m)


def obj_sym(g, kind):
    """Complete each object's symmetry about its own best centre."""
    bg = bg_of(g)
    h, w = shape(g)
    obs = objects(g, bg, True, True)
    if not obs or len(obs) > 10:
        return None
    m = [list(r) for r in g]
    for o in obs:
        pad = max(o.h, o.w)
        y0, x0, y1, x1 = max(0, o.y0 - pad), max(0, o.x0 - pad), min(h, o.y1 + pad), min(w, o.x1 + pad)
        sub = tuple(tuple(g[y][x] if (y, x) in set(o.pts) else bg for x in range(x0, x1)) for y in range(y0, y1))
        z = sym_best(sub, kind) if bg == 0 else None
        if z is None:
            continue
        for y in range(y0, y1):
            for x in range(x0, x1):
                v = z[y - y0][x - x0]
                if v != bg and m[y][x] == bg:
                    m[y][x] = v
    return G(m)


def sym_about(g, kind, rank, ph=False):
    """Reflect/rotate all non-bg cells about the centre of the bbox of one colour (rank among non-bg
    colours by frequency, -1 = least common) or of all content (rank None).
    kind: 0 lr, 1 ud, 2 lr+ud, 3 all 8 symmetries, 4 rotations only. ph paints new cells with the placeholder."""
    bg = bg_of(g)
    if rank is None:
        pts = [(y, x) for y, r in enumerate(g) for x, v in enumerate(r) if v != bg]
        if not pts:
            return None
    else:
        cs = [c for c, n in counts(g).most_common() if c != bg]
        if len(cs) < 2:
            return None
        c = cs[rank]
        pts = [(y, x) for y, r in enumerate(g) for x, v in enumerate(r) if v == c]
    ys = [p[0] for p in pts]
    xs = [p[1] for p in pts]
    sy, sx = min(ys) + max(ys), min(xs) + max(xs)  # doubled centre
    h, w = shape(g)
    m = [list(r) for r in g]
    def imgs(y, x):
        Y, X = 2 * y - sy, 2 * x - sx  # doubled offsets from centre
        if kind == 0:
            o = [(Y, -X)]
        elif kind == 1:
            o = [(-Y, X)]
        elif kind == 2:
            o = [(Y, -X), (-Y, X), (-Y, -X)]
        elif kind == 4:
            o = [(X, -Y), (-Y, -X), (-X, Y)]
        else:
            o = [(Y, -X), (-Y, X), (-Y, -X), (X, Y), (-X, -Y), (X, -Y), (-X, Y)]
        for a, b in o:
            if (a + sy) % 2 or (b + sx) % 2:
                continue
            yield (a + sy) // 2, (b + sx) // 2
    for y in range(h):
        for x in range(w):
            v = g[y][x]
            if v == bg:
                continue
            for a, b in imgs(y, x):
                if 0 <= a < h and 0 <= b < w and m[a][b] == bg:
                    m[a][b] = PH if ph else v
    return G(m)


def sample(g, k, ph):
    z = tuple(r[ph::k] for r in g[ph::k])
    return z if z and z[0] else None


def pad_edge(g):
    h, w = shape(g)
    if h + 2 > 30 or w + 2 > 30:
        return None
    bg = 0
    rows = [(bg,) + g[0] + (bg,)] + [(r[0],) + r + (r[-1],) for r in g] + [(bg,) + g[-1] + (bg,)]
    return tuple(rows)


def up_by_ncolors(g):
    bg = bg_of(g)
    k = len([c for c in counts(g) if c != bg])
    return upscale(g, k) if k >= 2 else None


def count_feature(g, what):
    bg = bg_of(g)
    if what == "ncol":
        return len([c for c in counts(g) if c != bg])
    if what == "nobj":
        return len(objects(g, bg, True, False))
    if what == "least":   # cells of the least common non-background colour
        cs = [n for c, n in counts(g).items() if c != bg]
        return min(cs) if cs else 0
    return 0


def by_count(g, what, op):
    """Count-dependent size: tile or scale the grid by k = a count taken from the grid itself."""
    k = count_feature(g, what)
    if k < 1 or k > 10:
        return None
    if op == "up":
        return upscale(g, k) if k >= 2 else None
    a, b = {"tile_h": (1, k), "tile_v": (k, 1), "tile_hv": (k, k)}[op]
    return tile(g, a, b)


def kron_mc(g):
    c = counts(g).most_common(1)[0][0]
    h, w = shape(g)
    if h * h > 30 or w * w > 30:
        return None
    bg = 0
    return tuple(tuple((g[y][x] if g[Y][X] == c else bg) for X in range(w) for x in range(w))
                 for Y in range(h) for y in range(h))


def band_colors(g):
    """Colours ordered along the axis where their mean positions spread most; a row or a column."""
    pos = {}
    for y, r in enumerate(g):
        for x, v in enumerate(r):
            pos.setdefault(v, []).append((y, x))
    if len(pos) < 2:
        return None
    my = {c: sum(p[0] for p in l) / len(l) for c, l in pos.items()}
    mx = {c: sum(p[1] for p in l) / len(l) for c, l in pos.items()}
    sy = max(my.values()) - min(my.values())
    sx = max(mx.values()) - min(mx.values())
    if sx >= sy:
        return (tuple(sorted(pos, key=lambda c: mx[c])),)
    return tuple((c,) for c in sorted(pos, key=lambda c: my[c]))


def crop_color_bbox(g, rank):
    bg = bg_of(g)
    cs = [c for c, n in counts(g).most_common() if c != bg]
    if not cs or rank >= len(cs) or -rank > len(cs):
        return None
    c = cs[rank]
    pts = [(y, x) for y, r in enumerate(g) for x, v in enumerate(r) if v == c]
    from .g import bbox
    return crop(g, *bbox(pts))


def crop_color_grow(g, rank, mode):
    bg = bg_of(g)
    cs = [c for c, n in counts(g).most_common() if c != bg]
    if not cs or rank >= len(cs) or -rank > len(cs):
        return None
    c = cs[rank]
    pts = [(y, x) for y, r in enumerate(g) for x, v in enumerate(r) if v == c]
    from .g import bbox
    y0, x0, y1, x1 = bbox(pts)
    h, w = shape(g)
    if mode in ("all", "v"):
        y0, y1 = max(0, y0 - 1), min(h, y1 + 1)
    if mode in ("all", "h"):
        x0, x1 = max(0, x0 - 1), min(w, x1 + 1)
    return crop(g, y0, x0, y1, x1)


def crop_inside_color(g, rank):
    z = crop_color_bbox(g, rank)
    if z is None or len(z) < 3 or len(z[0]) < 3:
        return None
    return tuple(r[1:-1] for r in z[1:-1])


def build():
    L = [
        ("rot90", rot90), ("rot180", rot180), ("rot270", rot270), ("fliplr", fliplr), ("flipud", flipud),
        ("T", T), ("antiT", antiT),
        ("crop_nonbg", crop_nonbg), ("crop_non0", crop_non0),
        ("compress", compress_dups), ("rm_bg_lines", remove_bg_lines), ("rm_sep", remove_sep_lines),
        ("up2", lambda g: upscale(g, 2)), ("up3", lambda g: upscale(g, 3)), ("up4", lambda g: upscale(g, 4)),
        ("down", downscale), ("down_maj", down_robust),
        ("tile2x2", lambda g: tile(g, 2, 2)), ("tile1x2", lambda g: tile(g, 1, 2)), ("tile2x1", lambda g: tile(g, 2, 1)),
        ("tile3x3", lambda g: tile(g, 3, 3)), ("tile1x3", lambda g: tile(g, 1, 3)), ("tile3x1", lambda g: tile(g, 3, 1)),
        ("mirror_h", mirror_h), ("mirror_v", mirror_v), ("mirror_4", mirror_4),
        ("mirror_h_rev", mirror_h_rev), ("mirror_v_rev", mirror_v_rev),
        ("top", lambda g: half(g, 0)), ("bottom", lambda g: half(g, 1)), ("left", lambda g: half(g, 2)), ("right", lambda g: half(g, 3)),
        ("grav_d", lambda g: gravity(g, 0)), ("grav_u", lambda g: gravity(g, 1)), ("grav_r", lambda g: gravity(g, 2)), ("grav_l", lambda g: gravity(g, 3)),
        ("fill_enclosed", fill_enclosed), ("fill_rect", fill_enclosed_rect), ("fill_sq", lambda g: fill_enclosed_rect(g, True)),
        ("fill_rect_b", lambda g: fill_enclosed_rect(g, False, True)), ("outline", outline_objects), ("bbox_fill", bbox_fill),
        ("sym_lr", lambda g: symmetrize(g, 0)), ("sym_ud", lambda g: symmetrize(g, 1)), ("sym_4", lambda g: symmetrize(g, 2)),
        ("sym_T", lambda g: symmetrize(g, 3)), ("sym_rot", lambda g: symmetrize(g, 4)), ("sym_8", lambda g: symmetrize(g, 5)),
        ("keep_c0", lambda g: keep_color_mask(g, 0)), ("keep_c1", lambda g: keep_color_mask(g, 1)), ("keep_clast", lambda g: keep_color_mask(g, -1)),
        ("rm_c0", lambda g: remove_color(g, 0)), ("rm_clast", lambda g: remove_color(g, -1)),
        ("denoise", denoise_small), ("keep_largest", keep_largest),
        ("ray_d", lambda g: extend_lines(g, 0)), ("ray_u", lambda g: extend_lines(g, 1)), ("ray_r", lambda g: extend_lines(g, 2)),
        ("ray_l", lambda g: extend_lines(g, 3)), ("ray_v", lambda g: extend_lines(g, 4)), ("ray_h", lambda g: extend_lines(g, 5)),
        ("ray_x", lambda g: extend_lines(g, 6)), ("ray_diag", lambda g: extend_lines(g, 7)),
        ("kron", kron_self), ("kron_inv", lambda g: kron_self(g, True)),
        ("most1", most_color_1x1), ("least1", least_color_1x1),
        ("p_and", lambda g: panel_op(g, "and")), ("p_or", lambda g: panel_op(g, "or")), ("p_xor", lambda g: panel_op(g, "xor")),
        ("p_nor", lambda g: panel_op(g, "nor")), ("p_anotb", lambda g: panel_op(g, "anotb")), ("p_bnota", lambda g: panel_op(g, "bnota")),
        ("p_over", lambda g: panel_op(g, "over")), ("p_under", lambda g: panel_op(g, "under")),
        ("p_over_bg", lambda g: panel_op(g, "over", True)), ("p_under_bg", lambda g: panel_op(g, "under", True)),
        ("p_and_bg", lambda g: panel_op(g, "and", True)), ("p_xor_bg", lambda g: panel_op(g, "xor", True)),
        ("p_or_bg", lambda g: panel_op(g, "or", True)), ("p_nor_bg", lambda g: panel_op(g, "nor", True)),
        ("pp_most", lambda g: panel_pick(g, "most")), ("pp_least", lambda g: panel_pick(g, "least")),
        ("pp_mostcol", lambda g: panel_pick(g, "mostcol")), ("pp_leastcol", lambda g: panel_pick(g, "leastcol")),
        ("pp_unique", lambda g: panel_pick(g, "unique")), ("pp_common", lambda g: panel_pick(g, "common")),
        ("border", border1), ("keymask", panel_keymask), ("overlay_objs", lambda g: overlay_objects(g, False)),
        ("overlay_anchor", lambda g: overlay_objects(g, True)), ("invert", invert_bg), ("maj3", majority3), ("obj_grid", lambda g: obj_layout_grid(g, False)), ("obj_grid_m", lambda g: obj_layout_grid(g, True)), ("proj_bottom", lambda g: project_centres(g, 0)), ("proj_top", lambda g: project_centres(g, 1)),
        ("proj_right", lambda g: project_centres(g, 2)), ("proj_left", lambda g: project_centres(g, 3)), ("roll_r", lambda g: roll(g, 0, 1)), ("roll_l", lambda g: roll(g, 0, -1)),
        ("roll_d", lambda g: roll(g, 1, 0)), ("roll_u", lambda g: roll(g, -1, 0)), ("corner_rays", lambda g: corner_rays(g, False)),
        ("corner_rays_in", lambda g: corner_rays(g, True)), ("center_in", lambda g: center_in_frame(g, 0, -1)),
        ("center_in2", lambda g: center_in_frame(g, -1, 0)), ("midplus", lambda g: midpoint_mark(g, True)),
        ("midpoint", lambda g: midpoint_mark(g, False)), ("kron_halves", kron_halves), ("inner", inner), ("colorbar", color_count_bar), ("connect", connect_same),
        ("conn_d", lambda g: connect_general(g, True, False)), ("conn_ph", lambda g: connect_general(g, False, True)),
        ("conn_dph", lambda g: connect_general(g, True, True)), ("conn_over", lambda g: connect_general(g, False, False, True)),
        ("lpath_v", lambda g: lpath(g, True)), ("bbox_c", lambda g: fill_color_bbox(g, False)),
        ("bbox_cph", lambda g: fill_color_bbox(g, True)), ("empty_rect", largest_empty_rect),
        ("hist", histogram), ("row_maj", row_majority), ("corner_rects", corner_rects), ("ray_alt_r", lambda g: ray_alt(g, 0)),
        ("ray_alt_d", lambda g: ray_alt(g, 1)), ("line_period", line_period), ("row_analogy", row_analogy), ("col_analogy", lambda g: T(row_analogy(T(g))) if row_analogy(T(g)) else None), ("ray_dr", lambda g: extend_lines(g, 8)), ("ray_ul", lambda g: extend_lines(g, 9)),
        ("ray_dl", lambda g: extend_lines(g, 10)), ("ray_ur", lambda g: extend_lines(g, 11)),
        ("embed2_tl", lambda g: embed(g, 2, 0)), ("embed2_tr", lambda g: embed(g, 2, 1)), ("embed2_bl", lambda g: embed(g, 2, 2)),
        ("embed2_br", lambda g: embed(g, 2, 3)), ("halo8", lambda g: halo(g, True)), ("halo4", lambda g: halo(g, False)), ("ext_right", lambda g: extend_lattice(g, "right")),
        ("ext_down", lambda g: extend_lattice(g, "down")), ("ext_left", lambda g: extend_lattice(g, "left")),
        ("ext_up", lambda g: extend_lattice(g, "up")), ("ext_out", lambda g: extend_lattice(g, "out")), ("bounce_r", lambda g: bounce_ray(g, 1)), ("bounce_l", lambda g: bounce_ray(g, -1)), ("stripe_maj", stripe_majority), ("col_maj", lambda g: T(row_majority(T(g)))), ("hist_asc", lambda g: histogram(g, False)), ("lpath_h", lambda g: lpath(g, False)),
        ("swap2", transpose_colors_swap), ("uniq_rows", unique_rows), ("uniq_cols", unique_cols),
        ("sort_rows", sort_rows_by_count), ("sort_cols", sort_cols_by_count),
        ("sq3", lambda g: fill_empty_squares(g, 3)), ("sq2", lambda g: fill_empty_squares(g, 2)),
        ("keep_blocks", keep_blocks), ("bands", band_colors), ("sample2a", lambda g: sample(g, 2, 0)), ("sample2b", lambda g: sample(g, 2, 1)),
        ("pad_edge", pad_edge), ("up_ncol", up_by_ncolors), ("kron_mc", kron_mc), ("symab_lr", lambda g: sym_about(g, 0, -1)), ("symab_ud", lambda g: sym_about(g, 1, -1)),
        ("symab_4", lambda g: sym_about(g, 2, -1)), ("symab0_4", lambda g: sym_about(g, 2, 0)),
        ("symall_8", lambda g: sym_about(g, 3, None)), ("symall_rot", lambda g: sym_about(g, 4, None)),
        ("symall_rotph", lambda g: sym_about(g, 4, None, True)), ("symall_8ph", lambda g: sym_about(g, 3, None, True)),
        ("symall_4", lambda g: sym_about(g, 2, None)), ("symbest_rotph", lambda g: sym_best(g, 4, True)),
        ("symbest_8", lambda g: sym_best(g, 3)), ("symbest_4", lambda g: sym_best(g, 2)), ("symbest_rot", lambda g: sym_best(g, 4)),
        ("symbest_lr", lambda g: sym_best(g, 0)), ("objsym8", lambda g: obj_sym(g, 3)), ("objsym4", lambda g: obj_sym(g, 2)), ("objsymrot", lambda g: obj_sym(g, 4)), ("symbest_ud", lambda g: sym_best(g, 1)), ("symab_8", lambda g: sym_about(g, 3, -1)), ("rooms", fill_rooms), ("shear0", lambda g: shear(g, 0)), ("shear1", lambda g: shear(g, 1)),
        ("shearT0", lambda g: T(shear(T(g), 0))), ("shearT1", lambda g: T(shear(T(g), 1))),
        ("top2", lambda g: keep_top_colors(g, 2)), ("top1", lambda g: keep_top_colors(g, 1)), ("mono_rect", crop_mono_rect), ("denoise1", denoise_diag1),
        ("crop_c0", lambda g: crop_color_bbox(g, 0)),
        ("grow_c0", lambda g: crop_color_grow(g, 0, "all")), ("grow_c1", lambda g: crop_color_grow(g, 1, "all")),
        ("grow_clast", lambda g: crop_color_grow(g, -1, "all")), ("growv_c0", lambda g: crop_color_grow(g, 0, "v")),
        ("growv_c1", lambda g: crop_color_grow(g, 1, "v")), ("growv_clast", lambda g: crop_color_grow(g, -1, "v")),
        ("growh_c0", lambda g: crop_color_grow(g, 0, "h")), ("growh_c1", lambda g: crop_color_grow(g, 1, "h")),
        ("growh_clast", lambda g: crop_color_grow(g, -1, "h")), ("crop_c1", lambda g: crop_color_bbox(g, 1)),
        ("crop_clast", lambda g: crop_color_bbox(g, -1)), ("in_c0", lambda g: crop_inside_color(g, 0)),
        ("in_c1", lambda g: crop_inside_color(g, 1)), ("in_clast", lambda g: crop_inside_color(g, -1)),
    ]
    L += make_obj_picks()
    L += [("stair_bar", stair_bar), ("max_obj_cols", max_objects_columns)]
    L += [(f"mmove_{'away' if a else 'to'}_{st}", (lambda a, st: lambda g: marker_move(g, a, st))(a, st))
          for a in (False, True) for st in ("one", "extent", "wall")]
    L += [("mcopy_%s_%s" % (pk, sd), (lambda sd, pk: lambda g: mirror_copy_largest(g, sd, pk))(sd, pk))
          for sd in "lrud" for pk in ("big", "top")]
    L += [("seed_stripes", seed_stripes), ("scale_to_frame", scale_to_frame)]
    L += [("into_holes", fit_into_holes), ("reflect_lines", lambda g: reflect_across_lines(g, False)),
          ("reflect_lines_keep", lambda g: reflect_across_lines(g, True)), ("scale_into_frame", scale_into_frame)]
    L += [("complete_tpl", lambda g: complete_templates(g, False)), ("complete_tpl8", lambda g: complete_templates(g, True)),
          ("cut_through", cut_through)]
    L += [("shoot1", lambda g: shoot_to_contact(g, 1)), ("shoot3", lambda g: shoot_to_contact(g, 3)),
          ("shoot_big", lambda g: shoot_to_contact(g, 1, True)),
          ("point_line", lambda g: sweep_pointer(g, False, False)), ("point_line_away", lambda g: sweep_pointer(g, True, False)),
          ("point_sweep", lambda g: sweep_pointer(g, False, True)), ("point_sweep_away", lambda g: sweep_pointer(g, True, True))]
    L += [("frame8", lambda g: frame_objects(g, True, 1)), ("frame4", lambda g: frame_objects(g, False, 1)),
          ("frame8_0", lambda g: frame_objects(g, True, 0))]
    L += [("recolor_major", lambda g: recolor_rank(g, 0)), ("recolor_minor", lambda g: recolor_rank(g, -1))]
    L += [(f"cnt_{w}_{o}", (lambda w, o: lambda g: by_count(g, w, o))(w, o))
          for w in ("ncol", "nobj", "least") for o in ("up", "tile_h", "tile_v", "tile_hv")]
    L += load_macros(dict(L))
    return L


def load_macros(base):
    """Library learning: frequent sequences from solved (development and generated) tasks become single
    transforms (arcsolve/macros.json, written by gen/learn.py)."""
    import json, os
    p = os.path.join(os.path.dirname(__file__), "macros.json")
    if not os.path.exists(p):
        return []
    out = []
    for path in json.load(open(p)):
        fs = [base[n] for n in path if n in base]
        if len(fs) != len(path):
            continue

        def f(g, fs=fs):
            for t in fs:
                g = t(g)
                if g is None or not g or len(g) > 30 or len(g[0]) > 30:
                    return None
            return g
        out.append(("m:" + "+".join(path), f))
    return out


TRANSFORMS = build()


def _ordered():
    """Search order learned from development-task statistics (arcsolve/order.json), if present."""
    import json, os
    p = os.path.join(os.path.dirname(__file__), "order.json")
    if not os.path.exists(p):
        return TRANSFORMS
    rank = {n: i for i, n in enumerate(json.load(open(p)))}
    return sorted(TRANSFORMS, key=lambda t: rank.get(t[0], len(rank)))


TRANSFORMS = _ordered()
