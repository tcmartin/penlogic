"""Solver families. Each yields (priority, method, test_predictions) for programs that reproduce
every demonstration pair. Lower priority values are tried first as attempts."""
import time
from collections import Counter, defaultdict
from .g import (G, shape, ok, cells, counts, bg_of, full, T, fliplr, flipud, rot90, rot180, rot270, antiT, VIEWS,
                crop, nonbg_bbox, objects, panels, split_lines, color_regions, Obj, recolor)


# ---------------------------------------------------------------- object selection

def obj_features(o, obs, g):
    h, w = shape(g)
    shp = o.shape_key()
    crop_ = o.crop()
    f = {
        "size": o.size, "h": o.h, "w": o.w, "area": o.h * o.w, "ncol": len(o.colors), "color": o.color,
        "fill": round(o.size / (o.h * o.w), 3),
        "border": int(o.y0 == 0 or o.x0 == 0 or o.y1 == h or o.x1 == w),
        "y0": o.y0, "x0": o.x0, "y1": -o.y1, "x1": -o.x1,
        "holes": sum(1 for r in crop_ for v in r if v == o.bg) if o.size < o.h * o.w else 0,
        "symlr": int(crop_ == fliplr(crop_)), "symud": int(crop_ == flipud(crop_)),
        "other": sum(1 for r in crop_ for v in r if v != o.bg) - o.size,
    }
    return f


def _sel_rules(feats_list):
    """feats_list: per pair, list of feature dicts. Yields (rule, selector-fn)."""
    keys = list(feats_list[0][0].keys()) if feats_list and feats_list[0] else []
    for k in keys:
        for rev in (True, False):
            def sel(fs, k=k, rev=rev):
                vals = [f[k] for f in fs]
                best = max(vals) if rev else min(vals)
                idx = [i for i, v in enumerate(vals) if v == best]
                return idx[0] if len(idx) == 1 else None
            yield (k, "max" if rev else "min"), sel
        def uniq(fs, k=k):
            vals = Counter(f[k] for f in fs)
            idx = [i for i, f in enumerate(fs) if vals[f[k]] == 1]
            return idx[0] if len(idx) == 1 else None
        yield (k, "unique"), uniq


def seg_configs():
    for diag in (True, False):
        for multi in (True, False):
            yield ("seg", diag, multi)
    yield ("color",)
    yield ("panel",)


def get_objects(g, cfg):
    if cfg[0] == "seg":
        obs = objects(g, None, cfg[1], cfg[2])
        return obs
    bg = bg_of(g)
    if cfg[0] == "color":
        by = defaultdict(list)
        for y, r in enumerate(g):
            for x, v in enumerate(r):
                if v != bg:
                    by[v].append((y, x))
        return [Obj(g, pts, bg) for pts in by.values()]
    if cfg[0] == "panel":
        sp = split_lines(g)
        if not sp:
            return []
        c, rows, cols = sp
        from .g import segments
        out = []
        for a, b in segments(len(g), rows):
            for x0, x1 in segments(len(g[0]), cols):
                pts = [(y, x) for y in range(a, b) for x in range(x0, x1)]
                o = Obj(g, pts, c)
                out.append(o)
        return out
    return []


def objsel(tin, tout, qs):
    for cfg in seg_configs():
        per = []
        bad = False
        for g in list(tin) + list(qs):
            obs = get_objects(g, cfg)
            if len(obs) < 2 or len(obs) > 60:
                bad = True
                break
            per.append(obs)
        if bad:
            continue
        n = len(tin)
        for rep in ("crop", "mask"):
            for vi, V in enumerate(VIEWS):
                matches = []
                for i in range(n):
                    m = [j for j, o in enumerate(per[i]) if V(getattr(o, rep)()) == tout[i]]
                    if not m:
                        break
                    matches.append(set(m))
                if len(matches) < n:
                    continue
                feats = [[obj_features(o, per[i], g) for o in per[i]] for i, g in enumerate(list(tin) + list(qs))]
                for rule, sel in _sel_rules(feats):
                    if all(sel(feats[i]) in matches[i] for i in range(n)):
                        preds = []
                        for i in range(n, len(per)):
                            j = sel(feats[i])
                            if j is None:
                                break
                            preds.append(V(getattr(per[i][j], rep)()))
                        else:
                            yield 5 + 0.1 * vi, f"objsel:{cfg}:{rep}:{vi}:{rule}", preds


# ---------------------------------------------------------------- local cell rules

def _ray_first(g, y, x, dy, dx, bg):
    h, w = len(g), len(g[0])
    y += dy
    x += dx
    while 0 <= y < h and 0 <= x < w:
        if g[y][x] != bg:
            return g[y][x]
        y += dy
        x += dx
    return -1


def key_fns():
    def nb3(g, y, x, bg, ctx):
        h, w = len(g), len(g[0])
        return tuple(g[y + a][x + b] if 0 <= y + a < h and 0 <= x + b < w else -1 for a in (-1, 0, 1) for b in (-1, 0, 1))

    def nb4(g, y, x, bg, ctx):
        h, w = len(g), len(g[0])
        return (g[y][x],) + tuple(g[y + a][x + b] if 0 <= y + a < h and 0 <= x + b < w else -1 for a, b in ((-1, 0), (1, 0), (0, -1), (0, 1)))

    def cnt8(g, y, x, bg, ctx):
        h, w = len(g), len(g[0])
        c = Counter(g[y + a][x + b] for a in (-1, 0, 1) for b in (-1, 0, 1) if (a or b) and 0 <= y + a < h and 0 <= x + b < w)
        return (g[y][x], tuple(sorted(c.items())))

    def rays4(g, y, x, bg, ctx):
        return (g[y][x],) + tuple(_ray_first(g, y, x, a, b, bg) for a, b in ((-1, 0), (1, 0), (0, -1), (0, 1)))

    def rays8(g, y, x, bg, ctx):
        return (g[y][x],) + tuple(_ray_first(g, y, x, a, b, bg) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b)

    def rowcol(g, y, x, bg, ctx):
        return (g[y][x], ctx["rows"][y], ctx["cols"][x])

    def rays4set(g, y, x, bg, ctx):
        s = frozenset(v for v in (_ray_first(g, y, x, a, b, bg) for a, b in ((-1, 0), (1, 0), (0, -1), (0, 1))) if v >= 0)
        return (g[y][x], s)

    def objk(g, y, x, bg, ctx):
        o = ctx["obj"].get((y, x))
        if o is None:
            return (g[y][x], None)
        return (g[y][x], o.size)

    def objshape(g, y, x, bg, ctx):
        o = ctx["obj"].get((y, x))
        if o is None:
            return (g[y][x], None)
        return (g[y][x], o.shape_key(), y - o.y0, x - o.x0)

    def objrank(g, y, x, bg, ctx):
        o = ctx["obj"].get((y, x))
        if o is None:
            return (g[y][x], None)
        return (g[y][x], ctx["rank"][id(o)])

    def objborder(g, y, x, bg, ctx):
        o = ctx["obj"].get((y, x))
        if o is None:
            return (g[y][x], None)
        hh, ww = shape(g)
        return (g[y][x], o.y0 == 0 or o.x0 == 0 or o.y1 == hh or o.x1 == ww)

    def enclosed(g, y, x, bg, ctx):
        return (g[y][x], ctx["enc"][y][x])

    def nb5(g, y, x, bg, ctx):
        h, w = len(g), len(g[0])
        return tuple(g[y + a][x + b] if 0 <= y + a < h and 0 <= x + b < w else -1 for a in range(-2, 3) for b in range(-2, 3))

    def parity(g, y, x, bg, ctx):
        return (g[y][x], y % 2, x % 2)

    def objncol(g, y, x, bg, ctx):
        o = ctx["objm"].get((y, x))
        if o is None:
            return (g[y][x], None)
        return (g[y][x], tuple(sorted(o.colors)))

    return [("nb4", nb4), ("nb3", nb3), ("cnt8", cnt8), ("rays4", rays4), ("rays4set", rays4set), ("rowcol", rowcol),
            ("objsize", objk), ("objrank", objrank), ("objborder", objborder), ("enclosed", enclosed),
            ("objncol", objncol), ("rays8", rays8), ("parity", parity), ("objshape", objshape), ("nb5", nb5)]


def make_ctx(g, bg):
    h, w = shape(g)
    ctx = {"rows": [frozenset(r) for r in g], "cols": [frozenset(c) for c in T(g)]}
    obs = objects(g, bg, False, False)
    ctx["obj"] = {p: o for o in obs for p in o.pts}
    sizes = sorted({o.size for o in obs})
    ctx["rank"] = {id(o): (sizes.index(o.size), len(sizes) - 1 - sizes.index(o.size)) for o in obs}
    obm = objects(g, bg, True, True)
    ctx["objm"] = {p: o for o in obm for p in o.pts}
    enc = [[0] * w for _ in range(h)]
    for c, pts in color_regions(g):
        if not any(y in (0, h - 1) or x in (0, w - 1) for y, x in pts):
            for y, x in pts:
                enc[y][x] = 1
    ctx["enc"] = enc
    return ctx


def local_rules(tin, tout, qs, deadline):
    if not all(shape(a) == shape(b) for a, b in zip(tin, tout)):
        return
    bgs = [bg_of(g) for g in tin]
    ctxs = [make_ctx(g, bg) for g, bg in zip(tin, bgs)]
    qbg = [bg_of(g) for g in qs]
    qctx = [make_ctx(g, bg) for g, bg in zip(qs, qbg)]
    for ki, (kname, kf) in enumerate(key_fns()):
        if time.process_time() > deadline:
            return
        table = {}
        bad = False
        for g, t, bg, ctx in zip(tin, tout, bgs, ctxs):
            for y in range(len(g)):
                for x in range(len(g[0])):
                    k = kf(g, y, x, bg, ctx)
                    v = t[y][x]
                    if table.setdefault(k, v) != v:
                        bad = True
                        break
                if bad:
                    break
            if bad:
                break
        if bad:
            continue
        # strict: every test key must be seen; lenient: unseen keys keep their colour
        preds, strict = [], True
        for g, bg, ctx in zip(qs, qbg, qctx):
            m = []
            for y in range(len(g)):
                row = []
                for x in range(len(g[0])):
                    k = kf(g, y, x, bg, ctx)
                    if k in table:
                        row.append(table[k])
                    else:
                        strict = False
                        row.append(g[y][x])
                m.append(tuple(row))
            preds.append(tuple(m))
        if strict:
            yield 20 + ki, "local:" + kname, preds
        else:
            yield 70 + ki, "local-lenient:" + kname, preds


# ---------------------------------------------------------------- pattern completion

def _period_fill(g, unknown):
    """Fill cells where unknown(y,x) using the smallest 2D translation period consistent with known cells."""
    h, w = shape(g)
    best = None
    for py in range(1, h + 1):
        for px in range(1, w + 1):
            if best and py * px >= best[0]:
                continue
            if py == h and px == w:
                continue
            cls = {}
            good = True
            for y in range(h):
                for x in range(w):
                    if unknown(y, x):
                        continue
                    k = (y % py, x % px)
                    if cls.setdefault(k, g[y][x]) != g[y][x]:
                        good = False
                        break
                if not good:
                    break
            if good:
                if all(((y % py, x % px) in cls) for y in range(h) for x in range(w) if unknown(y, x)):
                    best = (py * px, py, px, cls)
    if not best:
        return None
    _, py, px, cls = best
    return tuple(tuple(cls[(y % py, x % px)] if unknown(y, x) else g[y][x] for x in range(w)) for y in range(h))


def _sym_fill(g, unknown):
    """Fill unknown cells using mirror symmetries with any axis position (and transpose) consistent with known cells."""
    h, w = shape(g)
    m = [list(r) for r in g]
    unk = {(y, x) for y in range(h) for x in range(w) if unknown(y, x)}
    if not unk:
        return None
    syms = []
    # candidate maps: lr axis a (x' = a - x), ud axis b (y' = b - y), and transpose-like with offsets
    for a in range(w - 1, 2 * w - 2 + 1):
        syms.append(("lr", a))
    for a in range(0, w):
        syms.append(("lr", a))
    for b in range(0, 2 * h - 1):
        syms.append(("ud", b))
    for d in range(-h, w):
        syms.append(("tr", d))
    good = []
    for kind, a in set(syms):
        agree = 0
        okk = True
        for y in range(h):
            for x in range(w):
                if (y, x) in unk:
                    continue
                if kind == "lr":
                    yy, xx = y, a - x
                elif kind == "ud":
                    yy, xx = a - y, x
                else:
                    yy, xx = x - a, y + a
                if 0 <= yy < h and 0 <= xx < w and (yy, xx) not in unk and (yy, xx) != (y, x):
                    if g[yy][xx] != g[y][x]:
                        okk = False
                        break
                    agree += 1
            if not okk:
                break
        if okk and agree >= max(8, (h * w - len(unk)) // 4):
            good.append((kind, a))
    if not good:
        return None
    changed = True
    while unk and changed:
        changed = False
        for y, x in list(unk):
            for kind, a in good:
                if kind == "lr":
                    yy, xx = y, a - x
                elif kind == "ud":
                    yy, xx = a - y, x
                else:
                    yy, xx = x - a, y + a
                if 0 <= yy < h and 0 <= xx < w and (yy, xx) not in unk:
                    m[y][x] = m[yy][xx]
                    unk.discard((y, x))
                    changed = True
                    break
    if unk:
        return None
    return G(m)


def pattern_fill(tin, tout, qs):
    same = all(shape(a) == shape(b) for a, b in zip(tin, tout))
    # find mask colour: same-shape -> cells that change all share one input colour
    cands = []
    if same:
        cs = None
        for a, b in zip(tin, tout):
            ch = {a[y][x] for y in range(len(a)) for x in range(len(a[0])) if a[y][x] != b[y][x]}
            cs = ch if cs is None else cs & ch
        cands = sorted(cs or [])
    else:
        # output = filled content of the mask colour's bbox
        cs = None
        for a, b in zip(tin, tout):
            here = set()
            for c in set(cells(a)):
                bb = nonbg_bbox(tuple(tuple(1 if v == c else 0 for v in r) for r in a), 0)
                if bb and (bb[2] - bb[0], bb[3] - bb[1]) == shape(b):
                    here.add(c)
            cs = here if cs is None else cs & here
        cands = sorted(cs or [])
    for c in cands:
        for fname, filler in (("sym", _sym_fill), ("period", _period_fill)):
            good = True
            for a, b in zip(tin, tout):
                z = filler(a, lambda y, x, a=a: a[y][x] == c)
                if z is None:
                    good = False
                    break
                if not same:
                    bb = nonbg_bbox(tuple(tuple(1 if v == c else 0 for v in r) for r in a), 0)
                    z = crop(z, *bb)
                if z != b:
                    good = False
                    break
            if not good:
                continue
            preds = []
            for q in qs:
                z = filler(q, lambda y, x, q=q: q[y][x] == c)
                if z is None:
                    break
                if not same:
                    bb = nonbg_bbox(tuple(tuple(1 if v == c else 0 for v in r) for r in q), 0)
                    if not bb:
                        break
                    z = crop(z, *bb)
                preds.append(z)
            else:
                yield 8, f"fill:{fname}:{c}", preds


# ---------------------------------------------------------------- constant output

def constant(tin, tout, qs):
    if len(set(tout)) == 1:
        yield 90, "constant", [tout[0] for _ in qs]


def run_all(tin, tout, qs, t0, budget):
    deadline = t0 + budget * 0.5
    for fam in (lambda: objsel(tin, tout, qs), lambda: pattern_fill(tin, tout, qs),
                lambda: local_rules(tin, tout, qs, deadline), lambda: constant(tin, tout, qs)):
        if time.process_time() > deadline:
            break
        try:
            for r in fam():
                yield r
        except RecursionError:
            pass
