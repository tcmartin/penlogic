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
        "symT": int(crop_ == T(crop_)), "symr": int(crop_ == rot180(crop_)),
        "other": sum(1 for r in crop_ for v in r if v != o.bg) - o.size,
        "minority": (o.colors.most_common()[-1][1] if len(o.colors) > 1 else 0),
        "bboxcols": len({v for r in crop_ for v in r if v != o.bg}),
    }
    inbox = Counter(v for r in crop_ for v in r if v != o.bg)
    for c in range(10):
        f["has%d" % c] = int(c in inbox)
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
    # the unique object whose feature equals a value (taken from the first demonstration's objects)
    for k in ("color", "size", "h", "w", "ncol", "holes", "symlr", "symud", "symT", "border"):
        if k not in keys:
            continue
        for v in sorted({f[k] for f in feats_list[0]}):
            def eq(fs, k=k, v=v):
                idx = [i for i, f in enumerate(fs) if f[k] == v]
                return idx[0] if len(idx) == 1 else None
            yield (k, "eq", v), eq


def seg_configs():
    for diag in (True, False):
        for multi in (True, False):
            yield ("seg", diag, multi)
    yield ("color",)
    yield ("panel",)
    yield ("blocks",)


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
    if cfg[0] == "blocks":
        h, w = shape(g)
        if h % w == 0 and h > w:
            k = w
            return [Obj(g, [(y, x) for y in range(i * k, (i + 1) * k) for x in range(w)], -1) for i in range(h // k)]
        if w % h == 0 and w > h:
            k = h
            return [Obj(g, [(y, x) for y in range(h) for x in range(i * k, (i + 1) * k)], -1) for i in range(w // k)]
        return []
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
        for rep in ("crop", "mask", "solid", "color1"):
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
                        if all(per[i][sel(feats[i])].h * per[i][sel(feats[i])].w == len(tin[i]) * len(tin[i][0]) for i in range(n)):
                            continue
                        preds = []
                        for i in range(n, len(per)):
                            j = sel(feats[i])
                            if j is None:
                                break
                            preds.append(V(getattr(per[i][j], rep)()))
                        else:
                            yield 5 + 0.1 * vi, f"objsel:{cfg}:{rep}:{vi}:{rule}", preds
        # selected object under one colour renaming shared by all demonstrations (e.g. recoloured crop)
        from .search import color_map, apply_map
        for rep in ("crop", "mask"):
            cand = []
            for i in range(n):
                cand.append({j for j, o in enumerate(per[i]) if color_map(getattr(o, rep)(), tout[i], {}) is not None})
                if not cand[-1]:
                    break
            if len(cand) < n:
                continue
            feats = [[obj_features(o, per[i], g) for o in per[i]] for i, g in enumerate(list(tin) + list(qs))]
            for rule, sel in _sel_rules(feats):
                js = [sel(feats[i]) for i in range(len(per))]
                if any(js[i] not in cand[i] for i in range(n)) or any(j is None for j in js):
                    continue
                mp = {}
                for i in range(n):
                    mp = color_map(getattr(per[i][js[i]], rep)(), tout[i], mp)
                    if mp is None:
                        break
                if mp is None or all(a == b for a, b in mp.items()):
                    continue
                preds = [apply_map(getattr(per[i][js[i]], rep)(), mp) for i in range(n, len(per))]
                if all(p is not None for p in preds):
                    yield 7, f"objsel-recolor:{cfg}:{rep}:{rule}", preds
                    break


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

    def objholes(g, y, x, bg, ctx):
        o = ctx["obj"].get((y, x))
        if o is None:
            return (g[y][x], None)
        return (g[y][x], ctx["holes"](o))

    def objhw(g, y, x, bg, ctx):
        o = ctx["obj"].get((y, x))
        if o is None:
            return (g[y][x], None)
        return (g[y][x], o.h, o.w)

    def objsize8(g, y, x, bg, ctx):
        o = ctx["objd"].get((y, x))
        if o is None:
            return (g[y][x], None)
        return (g[y][x], o.size)

    def regrank(g, y, x, bg, ctx):
        return (g[y][x], ctx["regrank"][y][x])

    def objpos(g, y, x, bg, ctx):
        o = ctx["obj"].get((y, x))
        if o is None:
            return (g[y][x], None)
        dy, dx = y - o.y0, x - o.x0
        return (g[y][x], dy == 0, dy == o.h - 1, dx == 0, dx == o.w - 1, dy % 2, dx % 2)

    return [("nb4", nb4), ("nb3", nb3), ("cnt8", cnt8), ("rays4", rays4), ("rays4set", rays4set), ("rowcol", rowcol),
            ("objsize", objk), ("objrank", objrank), ("objborder", objborder), ("enclosed", enclosed),
            ("objncol", objncol), ("objholes", objholes), ("objhw", objhw), ("objsize8", objsize8), ("regrank", regrank), ("objpos", objpos), ("rays8", rays8), ("parity", parity), ("objshape", objshape), ("nb5", nb5)]


def make_ctx(g, bg):
    h, w = shape(g)
    ctx = {"rows": [frozenset(r) for r in g], "cols": [frozenset(c) for c in T(g)]}
    obs = objects(g, bg, False, False)
    ctx["obj"] = {p: o for o in obs for p in o.pts}
    sizes = sorted({o.size for o in obs})
    ctx["rank"] = {id(o): (sizes.index(o.size), len(sizes) - 1 - sizes.index(o.size)) for o in obs}
    ctx["objd"] = {p: o for o in objects(g, bg, True, False) for p in o.pts}

    hcache = {}

    def holes(o, cache=hcache):
        k = id(o)
        if k not in cache:
            m = o.mask()
            regs = color_regions(m)
            hh, ww = shape(m)
            cache[k] = sum(1 for c, pts in regs if c == o.bg and not any(y in (0, hh - 1) or x in (0, ww - 1) for y, x in pts))
        return cache[k]
    ctx["holes"] = holes
    obm = objects(g, bg, True, True)
    ctx["objm"] = {p: o for o in obm for p in o.pts}
    enc = [[0] * w for _ in range(h)]
    for c, pts in color_regions(g):
        if not any(y in (0, h - 1) or x in (0, w - 1) for y, x in pts):
            for y, x in pts:
                enc[y][x] = 1
    ctx["enc"] = enc
    regs = color_regions(g)
    bys = {}
    for c, pts in regs:
        bys.setdefault(c, []).append(len(pts))
    rr = [[None] * w for _ in range(h)]
    for c, pts in regs:
        l = sorted(set(bys[c]))
        n = len(pts)
        cnt = bys[c].count(n)
        key = (n == l[0], n == l[-1], cnt == 1)
        for y, x in pts:
            rr[y][x] = key
    ctx["regrank"] = rr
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
    """Fill unknown cells using the smallest translation lattice consistent with known cells.
    Cell class = (y mod py, (x + s*(y div py)) mod px) for a skew s.
    Candidates are tried in order of lattice area; cheap necessary checks on the two lattice generators
    (row period px, then the step (py, -s)) reject most candidates before the full class check."""
    h, w = shape(g)
    known = [(y, x, g[y][x]) for y in range(h) for x in range(w) if not unknown(y, x)]
    unk = [(y, x) for y in range(h) for x in range(w) if unknown(y, x)]
    if not unk or not known:
        return None
    K = [[not unknown(y, x) for x in range(w)] for y in range(h)]
    ky = max(y for y, x, v in known) - min(y for y, x, v in known) + 1
    kx = max(x for y, x, v in known) - min(x for y, x, v in known) + 1
    pys = list(range(1, min(ky, h - 1) + 1)) + [h]
    pxs = list(range(1, min(kx, w - 1) + 1)) + [w]
    rowok = {}
    for px in pxs:
        good = True
        for y, x, v in known:
            if x + px < w and K[y][x + px] and g[y][x + px] != v:
                good = False
                break
        rowok[px] = good
    combos = sorted(((py * px, py, px) for py in pys for px in pxs if rowok[px] and not (py == h and px == w)))
    for _, py, px in combos:
        for sk in range(0, px if py < h else 1):
            good = True
            if py < h:
                for y, x, v in known:
                    yy = y + py
                    if yy >= h:
                        break
                    xx = x - sk
                    if xx < 0:
                        xx += px
                    if xx < w and K[yy][xx] and g[yy][xx] != v:
                        good = False
                        break
            if not good:
                continue
            cls = {}
            for y, x, v in known:
                k = (y % py, (x + sk * (y // py)) % px)
                if cls.setdefault(k, v) != v:
                    good = False
                    break
            if good and all((y % py, (x + sk * (y // py)) % px) in cls for y, x in unk):
                return tuple(tuple(cls[(y % py, (x + sk * (y // py)) % px)] if unknown(y, x) else g[y][x] for x in range(w)) for y in range(h))
    return None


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


def _fit(tin, tout, qs, deadline):
    from .fit import fit_cells, fit_objects
    for r in fit_objects(tin, tout, qs, deadline):
        yield r
    for r in fit_cells(tin, tout, qs, deadline):
        yield r
    from .fit import fit_knn, fit_resize, fit_cells_prog, fit_icl
    for r in fit_icl(tin, tout, qs, deadline):
        yield r
    for r in fit_cells_prog(tin, tout, qs, deadline):
        yield r
    for r in fit_knn(tin, tout, qs, deadline):
        yield r
    for r in fit_resize(tin, tout, qs, deadline):
        yield r


FAM_TIME = {}
FAM_SHARE = 0.3  # one family may use at most this share of the family budget (CPU time)


class FamTimeout(Exception):
    pass


def _fam_alarm(*a):
    raise FamTimeout()


def run_all(tin, tout, qs, t0, budget):
    import signal
    deadline = t0 + budget * 0.3
    cap = max(0.3, budget * 0.3 * FAM_SHARE)
    for fam in (lambda: objsel(tin, tout, qs), lambda: pattern_fill(tin, tout, qs), lambda: repair(tin, tout, qs), lambda: extrapolate(tin, tout, qs), lambda: block_compose(tin, tout, qs),
                lambda: per_object(tin, tout, qs), lambda: slide(tin, tout, qs), lambda: periodic_extend(tin, tout, qs),
                lambda: block_reduce(tin, tout, qs), lambda: counting(tin, tout, qs), lambda: count_lookup(tin, tout, qs),
                lambda: stamps(tin, tout, qs), lambda: obj_stamps(tin, tout, qs), lambda: obj_stamps_ref(tin, tout, qs), lambda: rays(tin, tout, qs), lambda: move_toward(tin, tout, qs),
                lambda: templates(tin, tout, qs), lambda: translate(tin, tout, qs),
                lambda: panel_tables(tin, tout, qs), lambda: extend_inplace(tin, tout, qs),
                lambda: remap(tin, tout, qs), lambda: object_tables(tin, tout, qs),
                lambda: cell_tables(tin, tout, qs, deadline), lambda: _fit(tin, tout, qs, deadline), lambda: local_rules(tin, tout, qs, deadline), lambda: constant(tin, tout, qs),
                lambda: panel_lift(tin, tout, qs, deadline), lambda: pre_transformed(tin, tout, qs, deadline),
                lambda: object_then_cells(tin, tout, qs, deadline), lambda: post_transformed(tin, tout, qs, deadline)):
        now = time.process_time()
        if now > deadline:
            break
        # a family that runs too long is cut (CPU timer), so one slow family on a large grid cannot starve
        # the rest of the families and the search
        out = []
        old = signal.signal(signal.SIGVTALRM, _fam_alarm)
        signal.setitimer(signal.ITIMER_VIRTUAL, max(0.05, min(cap, deadline - now + 0.05)))
        try:
            for r in fam():
                out.append(r)
        except (RecursionError, FamTimeout):
            pass
        finally:
            signal.setitimer(signal.ITIMER_VIRTUAL, 0)
            signal.signal(signal.SIGVTALRM, old)
        FAM_TIME[fam.__code__.co_names[0]] = time.process_time() - now
        for r in out:
            yield r


def object_then_cells(tin, tout, qs, deadline):
    """Two interacting rules: an object action table (keyed by object features) fixes the objects, then a
    cell action table fitted on the result fixes the remaining cells (for example lines drawn from the
    recoloured objects). Only object tables that change something and leave a residual are tried."""
    if not all(shape(a) == shape(b) for a, b in zip(tin, tout)):
        return
    nf = len(OBJ_FEATS)
    subsets = [()] + [(i,) for i in range(nf)] + [(i, j) for i in range(nf) for j in range(i + 1, nf)]
    tried = 0
    seen = set()
    for diag, multi in ((False, False), (True, False)):
        data = []
        for a, b in zip(tin, tout):
            r = _obj_rows(a, diag, multi)
            if r is None:
                break
            bg, rows = r
            acts = [_obj_actions(o, b, bg) for o, f in rows]
            if any(not x for x in acts):
                break
            data.append((a, b, bg, rows, acts))
        if len(data) != len(tin):
            continue
        qrows = [_obj_rows(q, diag, multi) for q in qs]
        if any(r is None for r in qrows):
            continue
        for sub in subsets:
            if time.process_time() > deadline or tried >= 3:
                return
            agg = {}
            for a, b, bg, rows, acts in data:
                for (o, f), ac in zip(rows, acts):
                    k = tuple(f[i] for i in sub)
                    agg[k] = agg[k] & ac if k in agg else set(ac)
            if any(not v for v in agg.values()) or all(("keep",) in v for v in agg.values()):
                continue
            pick = {k: sorted(v)[0] for k, v in agg.items()}
            mid = [_obj_render(a, bg, [(o, pick[tuple(f[i] for i in sub)]) for o, f in rows]) for a, b, bg, rows, acts in data]
            if any(m is None for m in mid) or all(m == b for m, b in zip(mid, tout)) or tuple(mid) in seen:
                continue
            seen.add(tuple(mid))
            qmid = []
            for q, (bg, rows) in zip(qs, qrows):
                ks = [tuple(f[i] for i in sub) for o, f in rows]
                if any(k not in pick for k in ks):
                    qmid = None
                    break
                qmid.append(_obj_render(q, bg, [(o, pick[k]) for (o, f), k in zip(rows, ks)]))
            if not qmid or any(m is None for m in qmid):
                continue
            tried += 1
            for pri, m, preds in cell_tables(mid, list(tout), qmid, deadline):
                if m.startswith("table:"):
                    yield pri + 8, f"objcell:{diag}{multi}:" + "+".join(OBJ_FEATS[i] for i in sub) + ">" + m, preds
                    return


# ---------------------------------------------------------------- noise-robust repair (majority vote)

def _repair_lattice(g, skip=None, thresh=0.8):
    """Smallest translation lattice (with skew) on which a per-class majority explains >= thresh of the
    cells (cells of colour `skip` are treated as unknown); every cell becomes its class majority."""
    h, w = shape(g)
    if h * w < 16:
        return None
    known = [(y, x, g[y][x]) for y in range(h) for x in range(w) if g[y][x] != skip]
    if len(known) < 8:
        return None
    combos = sorted((py * px, py, px) for py in range(1, min(h, 8) + 1) for px in range(1, min(w, 8) + 1)
                    if py * px * 3 <= h * w and py * px > 1)
    limit = (1 - thresh) * len(known)
    for _, py, px in combos:
        for sk in range(0, px if py <= 3 else 1):
            # cheap necessary check: every class holding two different values contains at least one
            # non-majority cell, so more such classes than allowed errors rules the lattice out
            first = {}
            conflicted = set()
            bad = False
            for y, x, v in known:
                k = (y % py, (x + sk * (y // py)) % px)
                f = first.setdefault(k, v)
                if f != v and k not in conflicted:
                    conflicted.add(k)
                    if len(conflicted) > limit:
                        bad = True
                        break
            if bad or len(first) < py * px:
                continue
            cls = {}
            for y, x, v in known:
                k = (y % py, (x + sk * (y // py)) % px)
                c = cls.get(k)
                if c is None:
                    c = cls[k] = Counter()
                c[v] += 1
            agree = sum(c.most_common(1)[0][1] for c in cls.values())
            if agree < thresh * len(known):
                continue
            # every class needs a clear majority
            if any(len(c) > 1 and c.most_common(2)[0][1] == c.most_common(2)[1][1] for c in cls.values()):
                continue
            maj = {k: c.most_common(1)[0][0] for k, c in cls.items()}
            out = tuple(tuple(maj[(y % py, (x + sk * (y // py)) % px)] for x in range(w)) for y in range(h))
            return out if out != g else None
    return None


def _repair_mirror(g, skip=None, thresh=0.8):
    """Mirror symmetries (left-right, up-down, both diagonals for square grids) with any axis position
    that agree on >= thresh of the comparable cell pairs; every cell takes the majority over its orbit."""
    h, w = shape(g)
    maps = []
    for a in range(w // 2, w + w // 2):           # x' = a - x
        maps.append(("lr", a))
    for b in range(h // 2, h + h // 2):
        maps.append(("ud", b))
    bgc = bg_of(g)
    best = {}
    for kind, a in maps:
        agree = tot = 0
        for y in range(h):
            for x in range(w):
                yy, xx = (y, a - x) if kind == "lr" else (a - y, x)
                if 0 <= yy < h and 0 <= xx < w and (yy, xx) != (y, x):
                    u, v = g[y][x], g[yy][xx]
                    if u == skip or v == skip or (u == bgc and v == bgc):
                        continue
                    tot += 1
                    agree += u == v
        if tot >= max(12, h * w // 6) and agree >= thresh * tot:
            sc = (agree / tot, tot)
            if kind not in best or sc > best[kind][0]:
                best[kind] = (sc, a)
    good = [(k, v[1]) for k, v in best.items()]
    if h == w:
        for kind in ("T", "aT"):
            agree = tot = 0
            for y in range(h):
                for x in range(w):
                    yy, xx = (x, y) if kind == "T" else (w - 1 - x, h - 1 - y)
                    if (yy, xx) != (y, x) and g[y][x] != skip and g[yy][xx] != skip:
                        tot += 1
                        agree += g[y][x] == g[yy][xx]
            if tot >= 12 and agree >= thresh * tot:
                good.append((kind, 0))
    if not good:
        return None
    # keep at most one axis per direction (the best one)
    out = [list(r) for r in g]
    for y in range(h):
        for x in range(w):
            orbit = {(y, x)}
            frontier = [(y, x)]
            while frontier:
                p, q = frontier.pop()
                for kind, a in good:
                    if kind == "lr":
                        n = (p, a - q)
                    elif kind == "ud":
                        n = (a - p, q)
                    elif kind == "T":
                        n = (q, p)
                    else:
                        n = (w - 1 - q, h - 1 - p)
                    if 0 <= n[0] < h and 0 <= n[1] < w and n not in orbit:
                        orbit.add(n)
                        frontier.append(n)
            c = Counter(g[p][q] for p, q in orbit if g[p][q] != skip)
            if not c:
                return None
            m = c.most_common(2)
            if len(m) > 1 and m[0][1] == m[1][1]:
                if g[y][x] == skip:
                    return None
                continue
            out[y][x] = m[0][0]
    out = G(out)
    return out if out != g else None


def repair(tin, tout, qs):
    """Noisy or masked periodic / symmetric pictures, repaired by majority vote. The masked colour (if any)
    is the input colour that never survives in the output."""
    same = all(shape(a) == shape(b) for a, b in zip(tin, tout))
    skips = [None]
    gone = None
    for a, b in zip(tin, tout):
        ca = {v for r in a for v in r}
        cb = {v for r in b for v in r}
        gone = (ca - cb) if gone is None else gone & (ca - cb)
    skips += sorted(gone or [])
    for fname, fn in (("lattice", _repair_lattice), ("mirror", _repair_mirror)):
        for sk in skips:
            outs = []
            for a in tin:
                z = fn(a, sk)
                if z is None:
                    break
                outs.append(z)
            if len(outs) != len(tin):
                continue
            if same:
                if outs != list(tout):
                    continue
                preds = [fn(q, sk) for q in qs]
            else:
                # output = the repaired content of the masked area
                def cut(z, a):
                    pts = [(y, x) for y, r in enumerate(a) for x, v in enumerate(r) if v == sk]
                    if not pts:
                        return None
                    y0, y1 = min(p[0] for p in pts), max(p[0] for p in pts) + 1
                    x0, x1 = min(p[1] for p in pts), max(p[1] for p in pts) + 1
                    return crop(z, y0, x0, y1, x1)
                if sk is None or any(cut(z, a) != b for z, a, b in zip(outs, tin, tout)):
                    continue
                preds = []
                for q in qs:
                    z = fn(q, sk)
                    preds.append(cut(z, q) if z is not None else None)
            if all(p is not None for p in preds):
                yield 9, f"repair:{fname}:{sk}", preds
                return


def post_transformed(tin, tout, qs, deadline):
    """Composition the other way round from pre_transformed: a same-size family first, then a whole-grid
    transform. (1) The output seen through one of the 7 symmetries; (2) the output is a transform of
    its top-left block of the input's size (tiling, mirroring, scaling of a rule's result)."""
    from .g import INV_VIEWS
    from .transforms import TRANSFORMS
    fams = (lambda a, b, q: cell_tables(a, b, q, deadline), lambda a, b, q: _fit(a, b, q, deadline), lambda a, b, q: object_tables(a, b, q),
            lambda a, b, q: stamps(a, b, q), lambda a, b, q: rays(a, b, q), lambda a, b, q: templates(a, b, q),
            lambda a, b, q: move_toward(a, b, q), lambda a, b, q: repair(a, b, q))
    jobs = []
    if all(shape(a) == shape(INV_VIEWS[1](b)) or shape(a) == shape(b) for a, b in zip(tin, tout)):
        for vi in range(1, 8):
            tgt = [INV_VIEWS[vi](b) for b in tout]
            if all(shape(a) == shape(t) for a, t in zip(tin, tgt)) and tgt != list(tin):
                jobs.append((f"view{vi}", tgt, VIEWS[vi]))
    if all(len(b) >= len(a) and len(b[0]) >= len(a[0]) and (len(b), len(b[0])) != shape(a) for a, b in zip(tin, tout)):
        blocks = [tuple(r[:len(a[0])] for r in b[:len(a)]) for a, b in zip(tin, tout)]
        for name, f in TRANSFORMS:
            if time.process_time() > deadline:
                return
            try:
                if all(f(k) == b for k, b in zip(blocks, tout)):
                    jobs.append((name, blocks, f))
                    break
            except Exception:
                continue
    for tag, tgt, after in jobs:
        for fam in fams:
            if time.process_time() > deadline:
                return
            for pri, m, preds in fam(tin, tgt, qs):
                try:
                    out = [after(p) for p in preds]
                except Exception:
                    out = None
                if out and all(o is not None and ok(o) for o in out):
                    yield pri + 7, f"post:{tag}>{m}", out
                    break


# ---------------------------------------------------------------- sequence extrapolation into a (bigger) output

def _motif_vector(g, bg):
    """Smallest translation d such that every non-background cell, moved by d, lands on the same colour or
    on background (the pattern repeats along d and is unfinished), with real overlap."""
    h, w = shape(g)
    pts = [(y, x, g[y][x]) for y in range(h) for x in range(w) if g[y][x] != bg]
    if not pts or len(pts) > 400:
        return None
    best = None
    for dy in range(-6, 7):
        for dx in range(-6, 7):
            if (dy, dx) == (0, 0):
                continue
            agree = 0
            ok_ = True
            for y, x, v in pts:
                a, b = y + dy, x + dx
                if 0 <= a < h and 0 <= b < w:
                    u = g[a][b]
                    if u == bg:
                        continue
                    if u != v:
                        ok_ = False
                        break
                    agree += 1
            if ok_ and agree >= max(2, len(pts) // 3):
                key = (-agree, abs(dy) + abs(dx), dy, dx)
                if best is None or key < best[0]:
                    best = (key, (dy, dx))
    return best[1] if best else None


def _continue_motif(g, H, W, bg):
    h, w = shape(g)
    d = _motif_vector(g, bg)
    if d is None or H < h or W < w:
        return None
    out = [[bg] * W for _ in range(H)]
    for y in range(h):
        for x in range(w):
            out[y][x] = g[y][x]
    # continue the pattern both ways along d (cells that are still background take the colour one step back)
    for dy, dx in (d, (-d[0], -d[1])):
        ys = range(H) if dy >= 0 else range(H - 1, -1, -1)
        xs = list(range(W)) if dx >= 0 else list(range(W - 1, -1, -1))
        for y in ys:
            for x in xs:
                if out[y][x] == bg:
                    a, b = y - dy, x - dx
                    if 0 <= a < H and 0 <= b < W and out[a][b] != bg:
                        out[y][x] = out[a][b]
    return G(out)


def _corner_sequence(g, H, W, bg):
    """Colours that depend only on max(row, col) (nested corners): the sequence along the diagonal of the
    filled part repeats with its own period."""
    h, w = shape(g)
    n = 0
    while n < min(h, w) and all(g[i][n] != bg for i in range(n + 1)) and all(g[n][j] != bg for j in range(n + 1)):
        n += 1
    if n < 2:
        return None
    seq = [g[i][i] for i in range(n)]
    if any(g[y][x] != seq[max(y, x)] for y in range(n) for x in range(n)):
        return None
    return tuple(tuple(seq[max(y, x) % n] for x in range(W)) for y in range(H))


def extrapolate(tin, tout, qs):
    from .fit import _out_shape_rule
    rule = _out_shape_rule(tin, tout)
    if rule is None:
        return
    for name, fn in (("motif", _continue_motif), ("corners", _corner_sequence)):
        if all(fn(a, len(b), len(b[0]), bg_of(a)) == b for a, b in zip(tin, tout)):
            preds = []
            for q in qs:
                H, W = rule(shape(q))
                preds.append(fn(q, H, W, bg_of(q)) if 0 < H <= 30 and 0 < W <= 30 else None)
            if all(p is not None for p in preds):
                yield 11, "extrapolate:" + name, preds


def pre_transformed(tin, tout, qs, deadline):
    """Composition: a whole-grid transform first, then a same-size family (cell tables, stamps, rays,
    object tables, pattern fill) fitted on (transform(input), output)."""
    from .transforms import TRANSFORMS
    if all(shape(a) == shape(b) for a, b in zip(tin, tout)):
        pool = TRANSFORMS[:45]
    else:
        pool = TRANSFORMS
    seen = set()
    for name, f in pool:
        if time.process_time() > deadline:
            return
        try:
            ta = [f(a) for a in tin]
            if any(z is None or shape(z) != shape(b) for z, b in zip(ta, tout)):
                continue
            tq = [f(q) for q in qs]
        except Exception:
            continue
        if any(z is None or not ok(z) for z in tq):
            continue
        key = tuple(ta)
        if key in seen or ta == list(tin):
            continue
        seen.add(key)
        if any(v > 9 for z in ta + tq for r in z for v in r):
            continue
        for fam in (lambda: cell_tables(ta, tout, tq, deadline), lambda: _fit(ta, tout, tq, deadline), lambda: stamps(ta, tout, tq), lambda: rays(ta, tout, tq),
                    lambda: object_tables(ta, tout, tq), lambda: pattern_fill(ta, tout, tq)):
            if time.process_time() > deadline:
                return
            for pri, m, preds in fam():
                yield pri + 6, f"{name}>{m}", preds
                return


# ---------------------------------------------------------------- block composition of views

def block_compose(tin, tout, qs):
    ratios = {(len(b) // len(a), len(b[0]) // len(a[0])) if len(b) % len(a) == 0 and len(b[0]) % len(a[0]) == 0 else None
              for a, b in zip(tin, tout)}
    if len(ratios) != 1 or None in ratios:
        return
    (A, B), = ratios
    if A * B < 2 or A > 6 or B > 6:
        return
    plan = {}
    for i in range(A):
        for j in range(B):
            opts = None
            for a, b in zip(tin, tout):
                h, w = shape(a)
                blk = crop(b, i * h, j * w, (i + 1) * h, (j + 1) * w)
                here = set()
                for vi, V in enumerate(VIEWS):
                    z = V(a)
                    if shape(z) == (h, w) and z == blk:
                        here.add(("v", vi))
                bg = bg_of(a)
                if all(v == bg for r in blk for v in r):
                    here.add(("bg",))
                opts = here if opts is None else opts & here
                if not opts:
                    return
            plan[i, j] = sorted(opts)[0]
    preds = []
    for q in qs:
        h, w = shape(q)
        bg = bg_of(q)
        rows = []
        for i in range(A):
            blocks = []
            for j in range(B):
                p = plan[i, j]
                if p[0] == "v":
                    z = VIEWS[p[1]](q)
                    if shape(z) != (h, w):
                        return
                else:
                    z = full(h, w, bg)
                blocks.append(z)
            for y in range(h):
                rows.append(sum((blk[y] for blk in blocks), ()))
        preds.append(tuple(rows))
    yield 6, f"blocks:{A}x{B}", preds


# ---------------------------------------------------------------- per-object in-place transforms

def _obj_place(g, objs_new, bg):
    m = [list(r) for r in g]
    for o, z in objs_new:
        for y, x in o.pts:
            m[y][x] = bg
    h, w = shape(g)
    for o, z in objs_new:
        for dy, r in enumerate(z):
            for dx, v in enumerate(r):
                y, x = o.y0 + dy, o.x0 + dx
                if v != bg and 0 <= y < h and 0 <= x < w:
                    m[y][x] = v
    return G(m)


def per_object(tin, tout, qs):
    if not all(shape(a) == shape(b) for a, b in zip(tin, tout)):
        return
    for diag, multi in ((True, True), (False, False), (True, False)):
        for vi in range(1, 8):
            V = VIEWS[vi]
            def f(g):
                bg = bg_of(g)
                obs = objects(g, bg, diag, multi)
                if not obs or len(obs) > 30 or any(o.h == len(g) and o.w == len(g[0]) for o in obs):
                    return None
                new = []
                for o in obs:
                    z = V(o.mask())
                    if shape(z) != (o.h, o.w):
                        return None
                    new.append((o, z))
                return _obj_place(g, new, bg)
            if all(f(a) == b for a, b in zip(tin, tout)):
                preds = [f(q) for q in qs]
                if all(p is not None for p in preds):
                    yield 7, f"perobj:view{vi}:{diag}{multi}", preds
                    return
    # the same with any whole-grid transform applied to each object's own crop (shape kept, placed back)
    from .transforms import TRANSFORMS
    for diag, multi in ((True, True), (False, False), (True, False)):
        obs_all = [objects(a, bg_of(a), diag, multi) for a in tin]
        if any(not obs or len(obs) > 30 or any(o.h == len(a) and o.w == len(a[0]) for o in obs) for obs, a in zip(obs_all, tin)):
            continue
        if all(o.h * o.w <= 1 for obs in obs_all for o in obs):
            continue
        for name, T_ in TRANSFORMS:
            def f(g, obs=None):
                bg = bg_of(g)
                obs = obs if obs is not None else objects(g, bg, diag, multi)
                if not obs or len(obs) > 30:
                    return None
                new = []
                changed = False
                for o in obs:
                    m = o.mask()
                    try:
                        z = T_(m)
                    except Exception:
                        return None
                    if z is None or shape(z) != (o.h, o.w) or any(v > 9 for r in z for v in r):
                        return None
                    changed = changed or z != m
                    new.append((o, z))
                return _obj_place(g, new, bg) if changed else None
            if all(f(a, obs) == b for a, b, obs in zip(tin, tout, obs_all)):
                preds = [f(q) for q in qs]
                if all(p is not None for p in preds):
                    yield 11, f"perobj:{name}:{diag}{multi}", preds
                    return


# ---------------------------------------------------------------- sliding objects

def _slide(g, color_moves, d, bg, until_obstacle=True):
    """Move all objects whose colour is in color_moves in direction d until blocked."""
    h, w = shape(g)
    dy, dx = ((1, 0), (-1, 0), (0, 1), (0, -1))[d]
    obs = [o for o in objects(g, bg, True, True) if set(o.colors) <= color_moves]
    if not obs:
        return None
    m = [list(r) for r in g]
    # process in order closest to the wall first
    key = {0: lambda o: -o.y1, 1: lambda o: o.y0, 2: lambda o: -o.x1, 3: lambda o: o.x0}[d]
    for o in sorted(obs, key=key):
        for y, x in o.pts:
            m[y][x] = bg
        k = 0
        while True:
            nk = k + 1
            good = True
            for y, x in o.pts:
                a, b = y + dy * nk, x + dx * nk
                if not (0 <= a < h and 0 <= b < w) or m[a][b] != bg:
                    good = False
                    break
            if not good:
                break
            k = nk
        for y, x in o.pts:
            m[y + dy * k][x + dx * k] = g[y][x]
    return G(m)


def slide(tin, tout, qs):
    if not all(shape(a) == shape(b) for a, b in zip(tin, tout)):
        return
    allc = set()
    for a in tin:
        allc |= set(cells(a))
    for d in range(4):
        for c in sorted(allc):
            for mode in ("only", "except"):
                def f(g, c=c, mode=mode):
                    bg = bg_of(g)
                    cs = set(cells(g)) - {bg}
                    mv = {c} if mode == "only" else cs - {c}
                    if not mv or (mode == "only" and c not in cs):
                        return None
                    return _slide(g, mv, d, bg)
                if all(f(a) == b for a, b in zip(tin, tout)):
                    preds = [f(q) for q in qs]
                    if all(p is not None for p in preds):
                        yield 9, f"slide:{d}:{mode}{c}", preds
                        return


# ---------------------------------------------------------------- output shape prediction

def predict_shapes(tin, tout, qs):
    """Return list of candidate output shapes for each query (same order for all), simplest first."""
    rules = []
    ins = [shape(a) for a in tin]
    outs = [shape(b) for b in tout]
    if len(set(outs)) == 1:
        rules.append(lambda s, o=outs[0]: o)
    if all(i == o for i, o in zip(ins, outs)):
        rules.append(lambda s: s)
    if all(i == o[::-1] for i, o in zip(ins, outs)):
        rules.append(lambda s: s[::-1])
    for ky in range(1, 5):
        for kx in range(1, 5):
            if all(o == (i[0] * ky, i[1] * kx) for i, o in zip(ins, outs)) and (ky, kx) != (1, 1):
                rules.append(lambda s, ky=ky, kx=kx: (s[0] * ky, s[1] * kx))
    dy = {o[0] - i[0] for i, o in zip(ins, outs)}
    dx = {o[1] - i[1] for i, o in zip(ins, outs)}
    if len(dy) == 1 and len(dx) == 1:
        a, b = dy.pop(), dx.pop()
        rules.append(lambda s, a=a, b=b: (s[0] + a, s[1] + b))
    def dimfns(k):
        fs = []
        iv = [i[k] for i in ins]
        ov = [o[k] for o in outs]
        for a in range(1, 6):
            b = ov[0] - a * iv[0]
            if all(o == a * i + b for i, o in zip(iv, ov)):
                fs.append(lambda v, a=a, b=b: a * v + b)
        if len(set(ov)) == 1:
            fs.append(lambda v, c=ov[0]: c)
        return fs
    for fy in dimfns(0):
        for fx in dimfns(1):
            rules.append(lambda s, fy=fy, fx=fx: (fy(s[0]), fx(s[1])))
    res = []
    for r in rules:
        ss = [r(shape(q)) for q in qs]
        if all(1 <= s[0] <= 30 and 1 <= s[1] <= 30 for s in ss) and ss not in res:
            res.append(ss)
    return res


def min_period(g, exact=True):
    h, w = shape(g)
    best = None
    for py in range(1, h + 1):
        for px in range(1, w + 1):
            if best and py * px >= best[0] * best[1]:
                continue
            if all(g[y][x] == g[y % py][x % px] for y in range(h) for x in range(w)):
                best = (py, px)
    return best


def periodic_extend(tin, tout, qs):
    if all(shape(a) == shape(b) for a, b in zip(tin, tout)):
        return
    from .search import fits, apply_map
    def make(g, s):
        p = min_period(g)
        if p is None or p == shape(g):
            # allow treating the whole input as one tile
            p = shape(g)
        py, px = p
        return tuple(tuple(g[y % py][x % px] for x in range(s[1])) for y in range(s[0]))
    def lattice(g, s):
        H, W = s
        h, w = shape(g)
        if H < h or W < w:
            return None
        canvas = tuple(tuple(g[y][x] if y < h and x < w else -1 for x in range(W)) for y in range(H))
        return _period_fill(canvas, lambda y, x: y >= h or x >= w)
    def bounce(g, s):
        H, W = s
        h, w = shape(g)
        def tri(i, n):
            if n == 1:
                return 0
            k = i % (2 * (n - 1))
            return k if k < n else 2 * (n - 1) - k
        return tuple(tuple(g[tri(y, h)][tri(x, w)] for x in range(W)) for y in range(H))
    tile_make = make
    for mode in ("tile", "lattice", "bounce"):
        make = {"tile": tile_make, "lattice": lattice, "bounce": bounce}[mode]
        preds_tr = [make(a, shape(b)) for a, b in zip(tin, tout)]
        if any(p is None for p in preds_tr):
            continue
        mp = fits(preds_tr, tout)
        if mp is None:
            continue
        for ss in predict_shapes(tin, tout, qs):
            preds = [make(q, s) for q, s in zip(qs, ss)]
            if any(p is None for p in preds):
                continue
            preds = [apply_map(p, mp) for p in preds]
            if all(p is not None for p in preds):
                yield 12, "extend:" + mode, preds
                break


# ---------------------------------------------------------------- block reduction (each output cell summarises a block)

def _blocks_for(g, oshape):
    """Partition g into oshape[0] x oshape[1] blocks: by separator lines if they match, else equal division."""
    R, C = oshape
    p = panels(g)
    if p:
        c, grid2 = p
        if len(grid2) == R and len(grid2[0]) == C:
            return grid2, c
    h, w = shape(g)
    if h % R == 0 and w % C == 0 and (h, w) != (R, C):
        a, b = h // R, w // C
        return [[crop(g, i * a, j * b, (i + 1) * a, (j + 1) * b) for j in range(C)] for i in range(R)], None
    return None


def _reducers():
    def maj_nonbg(blk, bg):
        c = Counter(v for r in blk for v in r if v != bg)
        if not c:
            return bg
        m = c.most_common()
        return m[0][0] if len(m) == 1 or m[0][1] > m[1][1] else -1
    def anyc(blk, bg):
        return 10 if any(v != bg for r in blk for v in r) else bg
    def allc(blk, bg):
        return 10 if all(v != bg for r in blk for v in r) else bg
    def least_nonbg(blk, bg):
        c = Counter(v for r in blk for v in r if v != bg)
        if not c:
            return bg
        m = c.most_common()
        return m[-1][0] if len(m) == 1 or m[-1][1] < m[-2][1] else -1
    def maj(blk, bg):
        c = Counter(v for r in blk for v in r).most_common()
        return c[0][0] if len(c) == 1 or c[0][1] > c[1][1] else -1
    return [("maj_nonbg", maj_nonbg), ("any", anyc), ("all", allc), ("least", least_nonbg), ("maj", maj)]


def block_reduce(tin, tout, qs):
    from .search import fits, apply_map
    if all(shape(a) == shape(b) for a, b in zip(tin, tout)):
        return
    for rname, red in _reducers():
        def f(g, os):
            bl = _blocks_for(g, os)
            if bl is None:
                return None
            blocks, sep = bl
            bg = bg_of(g)
            out = tuple(tuple(red(b, bg if sep is None or bg != sep else 0) for b in row) for row in blocks)
            if any(v < 0 for r in out for v in r):
                return None
            return out
        preds_tr = [f(a, shape(b)) for a, b in zip(tin, tout)]
        if any(p is None for p in preds_tr):
            continue
        mp = fits(preds_tr, tout)
        if mp is None:
            continue
        for ss in predict_shapes(tin, tout, qs):
            preds = [f(q, s) for q, s in zip(qs, ss)]
            if all(p is not None for p in preds):
                preds = [apply_map(p, mp) for p in preds]
                if all(p is not None for p in preds):
                    yield 11, "reduce:" + rname, preds
                    return
        # shape derived from the partition itself (panels)
        def f2(g):
            p = panels(g)
            if not p:
                return None
            return f(g, (len(p[1]), len(p[1][0])))
        if all(f2(a) == p for a, p in zip(tin, preds_tr)):
            preds = [f2(q) for q in qs]
            if all(p is not None for p in preds):
                preds = [apply_map(p, mp) for p in preds]
                if all(p is not None for p in preds):
                    yield 11, "reduce-panels:" + rname, preds
                    return


# ---------------------------------------------------------------- counting

def _count_feats(g):
    bg = bg_of(g)
    f = {}
    for diag in (False, True):
        for multi in (False, True):
            obs = objects(g, bg, diag, multi)
            f[f"nobj{int(diag)}{int(multi)}"] = len(obs)
            if obs:
                f[f"maxobj{int(diag)}{int(multi)}"] = max(o.size for o in obs)
    c = counts(g)
    f["ncells"] = sum(n for v, n in c.items() if v != bg)
    f["ncolors"] = len([v for v in c if v != bg])
    nb = [v for v, n in c.most_common() if v != bg]
    f["maincolor"] = nb[0] if nb else -1
    for v in range(10):
        f[f"c{v}"] = c.get(v, 0)
        f[f"o{v}"] = sum(1 for o in objects(g, bg, True, False) if o.color == v)
        f[f"ob{v}"] = sum(1 for o in objects(g, bg, False, False) if o.color == v and o.size > 1)
    return f


def count_lookup(tin, tout, qs):
    """Output is one of the demonstration outputs, chosen by a count that separates them (the test count
    must have been seen), or a fixed-shape output filled in a learned order (nested fills)."""
    if len(set(tout)) < 2:
        return
    # only for small answer sets: outputs repeat across demos, or are tiny
    if not (len(set(tout)) < len(tout) or all(len(b) * len(b[0]) <= 9 for b in tout)):
        return
    fe = [_count_feats(a) for a in tin]
    qf = [_count_feats(q) for q in qs]
    for k in fe[0]:
        table = {}
        okk = True
        for f, b in zip(fe, tout):
            if table.setdefault(f.get(k, 0), b) != b:
                okk = False
                break
        if not okk or len(table) < 2:
            continue
        if all(f.get(k, 0) in table for f in qf):
            yield 65, f"countlookup:{k}", [table[f.get(k, 0)] for f in qf]
            return


def counting(tin, tout, qs):
    if all(shape(a) == shape(b) for a, b in zip(tin, tout)):
        return
    fe = [_count_feats(a) for a in tin]
    qf = [_count_feats(q) for q in qs]
    outs_uniform = all(len(set(cells(b))) <= 2 for b in tout)
    if not outs_uniform:
        return
    def colour_rules():
        yield "const", lambda g, b=None: None
        yield "mostnonbg", lambda g: (lambda c: c[0][0] if c else None)([x for x in counts(g).most_common() if x[0] != bg_of(g)])
        yield "leastnonbg", lambda g: (lambda c: c[-1][0] if c else None)([x for x in counts(g).most_common() if x[0] != bg_of(g)])
    for k in fe[0]:
        vals = [f.get(k, 0) for f in fe]
        if any(v <= 0 or v > 30 for v in vals):
            continue
        for layout in ("row", "col", "square", "diag", "fill"):
            def build(n, c, bgc, os=None, layout=layout):
                if layout == "row":
                    return ((c,) * n,)
                if layout == "col":
                    return tuple((c,) for _ in range(n))
                if layout == "square":
                    return full(n, n, c)
                if layout == "diag":
                    return tuple(tuple(c if x == y else bgc for x in range(n)) for y in range(n))
                H, W = os
                if n > H * W:
                    return None
                return tuple(tuple(c if y * W + x < n else bgc for x in range(W)) for y in range(H))
            if layout == "fill" and len({shape(b) for b in tout}) != 1:
                continue
            os = shape(tout[0])
            for cname, cr in colour_rules():
                good = True
                const_c = None
                bgc = 0
                for a, b, f in zip(tin, tout, fe):
                    if cname == "const":
                        cs = Counter(cells(b)).most_common()
                        c = cs[-1][0] if layout in ("fill", "diag") and len(cs) > 1 else cs[0][0]
                        if const_c is None:
                            const_c = c
                        c = const_c
                    else:
                        c = cr(a)
                    if layout in ("fill", "diag"):
                        cs = [v for v in set(cells(b)) if v != c]
                        bgc = cs[0] if cs else 0
                    z = build(f[k], c, bgc, os)
                    if z != b:
                        good = False
                        break
                if not good:
                    continue
                preds = []
                for q, f in zip(qs, qf):
                    n = f.get(k, 0)
                    c = const_c if cname == "const" else cr(q)
                    if n <= 0 or n > 30 or c is None:
                        break
                    z = build(n, c, bgc, os)
                    if z is None:
                        break
                    preds.append(z)
                else:
                    yield 14, f"count:{k}:{layout}:{cname}", preds
                    return


# ---------------------------------------------------------------- stamps around single pixels

def obj_stamps(tin, tout, qs):
    """Each single-colour object paints a fixed pattern relative to its bounding box (learned per colour and size)."""
    if not all(shape(a) == shape(b) for a, b in zip(tin, tout)):
        return
    R = 2
    pats = {}
    for a, b in zip(tin, tout):
        bg = bg_of(a)
        h, w = shape(a)
        for o in objects(a, bg, True, False):
            k = (o.color, o.h, o.w)
            here = {}
            for dy in range(-R, o.h + R):
                for dx in range(-R, o.w + R):
                    y, x = o.y0 + dy, o.x0 + dx
                    if 0 <= y < h and 0 <= x < w and a[y][x] == bg:
                        here[(dy, dx)] = b[y][x]
            if k not in pats:
                pats[k] = here
            else:
                pats[k] = {d: v for d, v in pats[k].items() if here.get(d, v) == v}
    bg0 = bg_of(tin[0])
    pats = {k: {d: v for d, v in p.items() if v != bg0} for k, p in pats.items()}
    if not any(pats.values()):
        return
    def f(g):
        bg = bg_of(g)
        h, w = shape(g)
        m = [list(r) for r in g]
        for o in objects(g, bg, True, False):
            p = pats.get((o.color, o.h, o.w))
            if p is None:
                if any(k[0] == o.color for k in pats):
                    return None
                continue
            for (dy, dx), v in p.items():
                y, x = o.y0 + dy, o.x0 + dx
                if 0 <= y < h and 0 <= x < w and g[y][x] == bg:
                    m[y][x] = v
        return G(m)
    if all(f(a) == b for a, b in zip(tin, tout)):
        preds = [f(q) for q in qs]
        if all(p is not None for p in preds):
            yield 13, "objstamp", preds


def stamps(tin, tout, qs):
    """Each input cell of colour c paints a fixed pattern of offsets (learned) onto background cells."""
    if not all(shape(a) == shape(b) for a, b in zip(tin, tout)):
        return
    bgs = [bg_of(a) for a in tin]
    colors = set()
    for a, bg in zip(tin, bgs):
        colors |= {v for v in cells(a) if v != bg}
    for R in (1, 2, 3):
        pat = {}
        for c in sorted(colors):
            offs = None
            for a, b, bg in zip(tin, tout, bgs):
                h, w = shape(a)
                for y in range(h):
                    for x in range(w):
                        if a[y][x] != c:
                            continue
                        here = {}
                        for dy in range(-R, R + 1):
                            for dx in range(-R, R + 1):
                                if (dy or dx) and 0 <= y + dy < h and 0 <= x + dx < w:
                                    here[(dy, dx)] = b[y + dy][x + dx]
                        if offs is None:
                            offs = here
                        else:
                            offs = {k: v for k, v in offs.items() if here.get(k, v) == v}
            if offs:
                p = {k: v for k, v in offs.items() if v != bgs[0] and v not in (None,)}
                if p:
                    pat[c] = p
        if not pat:
            continue
        def f(g):
            bg = bg_of(g)
            h, w = shape(g)
            m = [list(r) for r in g]
            for y in range(h):
                for x in range(w):
                    p = pat.get(g[y][x])
                    if not p:
                        continue
                    for (dy, dx), v in p.items():
                        a, b = y + dy, x + dx
                        if 0 <= a < h and 0 <= b < w and g[a][b] == bg:
                            m[a][b] = v
            return G(m)
        if all(f(a) == b for a, b in zip(tin, tout)):
            yield 13, f"stamp:{R}", [f(q) for q in qs]
            return


# ---------------------------------------------------------------- rays shot from objects

DIRS8 = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]


def _ray_cells(g, o, d, bg, stop):
    """Cells reached by rays from the object's leading cells in direction d. stop: 'any' stops at non-bg, 'border' passes over."""
    h, w = shape(g)
    dy, dx = d
    proj = [y * dy + x * dx for y, x in o.pts]
    m = max(proj)
    out = []
    for (y, x), p in zip(o.pts, proj):
        if p != m:
            continue
        a, b = y + dy, x + dx
        seg = []
        hit = None
        while 0 <= a < h and 0 <= b < w:
            if g[a][b] != bg:
                if hit is None:
                    hit = g[a][b]
                if stop != "border":
                    break
            else:
                seg.append((a, b))
            a += dy
            b += dx
        if stop in ("any", "border") or (stop == "hit" and hit is not None) or (stop == "miss" and hit is None) \
                or (isinstance(stop, int) and hit == stop):
            out += seg
    return out


def rays(tin, tout, qs):
    """Each (colour, direction) may shoot rays from the object's leading cells, with a stop rule
    (first contact / pass over / only if it hits something / only if it hits colour h / only if it
    reaches the border) and a paint colour, all learned from the demonstrations."""
    if not all(shape(a) == shape(b) for a, b in zip(tin, tout)):
        return
    common = set(range(10))
    for a in tin:
        common &= set(cells(a))
    for diag, multi in ((True, False), (False, False), (True, True)):
        data = []
        for a, b in zip(tin, tout):
            bg = bg_of(a)
            data.append((a, b, bg, objects(a, bg, diag, multi)))
        cols = set()
        for a, b, bg, obs in data:
            cols |= {o.color for o in obs}
        stops = ["any", "hit", "miss"] + sorted(common - {bg_of(tin[0])}) + ["border"]
        rules = []
        for c in sorted(cols):
            for d in DIRS8:
                best = None
                for stop in stops:
                    seen = Counter()
                    for a, b, bg, obs in data:
                        for o in obs:
                            if o.color != c:
                                continue
                            for y, x in _ray_cells(a, o, d, bg, stop):
                                seen[b[y][x]] += 1
                    if seen:
                        k, n = seen.most_common(1)[0]
                        tot = sum(seen.values())
                        score = n - 2 * (tot - n)
                        if n >= 0.6 * tot and k != bg_of(tin[0]) and (best is None or score > best[0]):
                            best = (score, (c, d, stop, k))
                if best:
                    rules.append(best[1])
        if not rules:
            continue
        for order in ("asis", "vlast", "hlast"):
            if order == "asis":
                rr = rules
            elif order == "vlast":
                rr = sorted(rules, key=lambda r: r[1][1] == 0)
            else:
                rr = sorted(rules, key=lambda r: r[1][0] == 0)
            def f(g, rules=rr):
                bg = bg_of(g)
                m = [list(r) for r in g]
                obs = objects(g, bg, diag, multi)
                for c, d, stop, k in rules:
                    for o in obs:
                        if o.color == c:
                            for y, x in _ray_cells(g, o, d, bg, stop):
                                m[y][x] = k
                return G(m)
            if all(f(a) == b for a, b in zip(tin, tout)):
                yield 12, f"rays:{diag}{multi}:{order}", [f(q) for q in qs]
                return


# ---------------------------------------------------------------- move one colour toward another until contact

def _move_toward(g, mc, tc, bg):
    h, w = shape(g)
    mov = [(y, x) for y in range(h) for x in range(w) if g[y][x] == mc]
    tgt = [(y, x) for y in range(h) for x in range(w) if g[y][x] == tc]
    if not mov or not tgt:
        return None
    from .g import bbox
    a0, b0, a1, b1 = bbox(mov)
    c0, d0, c1, d1 = bbox(tgt)
    if a1 <= c0:
        d = (1, 0)
    elif c1 <= a0:
        d = (-1, 0)
    elif b1 <= d0:
        d = (0, 1)
    elif d1 <= b0:
        d = (0, -1)
    else:
        return None
    m = [list(r) for r in g]
    for y, x in mov:
        m[y][x] = bg
    k = 0
    while True:
        nk = k + 1
        okk = True
        for y, x in mov:
            p, q = y + d[0] * nk, x + d[1] * nk
            if not (0 <= p < h and 0 <= q < w) or m[p][q] != bg:
                okk = False
                break
        if not okk:
            break
        k = nk
    for y, x in mov:
        m[y + d[0] * k][x + d[1] * k] = mc
    return G(m)


def _move_each_toward(g, mc, tc, bg, diag8=False, recolor=False, delete=False):
    """Each object of colour mc moves straight (4 or 8 directions) toward the nearest cell of colour tc
    (tc == -1: another object of the same colour) and stops on contact; optionally takes the target's
    colour, and objects with no target in line are optionally deleted."""
    h, w = shape(g)
    obs = [o for o in objects(g, bg, True, False) if o.color == mc]
    if not obs:
        return None
    if tc == -1:
        mov_ids = {id(o) for o in obs if o.size == 1}
        tgt_all = {p for o in obs if id(o) not in mov_ids for p in o.pts}
        obs = [o for o in obs if id(o) in mov_ids]
        tgt = tgt_all
    else:
        tgt = {(y, x) for y in range(h) for x in range(w) if g[y][x] == tc}
    if not tgt or not obs:
        return None
    m = [list(r) for r in g]
    moves = []
    dirs = DIRS8 if diag8 else DIRS8[:4]
    for o in obs:
        best = None
        for d in dirs:
            for k in range(1, 31):
                if any((y + d[0] * k, x + d[1] * k) in tgt for y, x in o.pts):
                    if best is None or k < best[0]:
                        best = (k, d)
                    break
        if best is None:
            if delete:
                moves.append((o, (0, 0), None))
            continue
        k, d = best
        moves.append((o, d, k - 1))
    if not moves:
        return None
    for o, d, k in moves:
        for y, x in o.pts:
            m[y][x] = bg
    for o, d, k in moves:
        if k is None:
            continue
        col = tc if (recolor and tc >= 0) else mc
        for y, x in o.pts:
            a, b = y + d[0] * k, x + d[1] * k
            if 0 <= a < h and 0 <= b < w:
                m[a][b] = col
    return G(m)


def _move_physical(g, mc, tc, bg, recolor=False):
    """Objects of colour mc (mc == -1: all colours except tc) slide straight toward the nearest in-line cell
    of colour tc, nearest objects first, stopping at the first obstacle; optionally take colour tc."""
    h, w = shape(g)
    tgt = {(y, x) for y in range(h) for x in range(w) if g[y][x] == tc}
    if not tgt:
        return None
    obs = [o for o in objects(g, bg, True, False) if (o.color == mc or (mc == -1 and o.color != tc))]
    plans = []
    for o in obs:
        best = None
        for d in DIRS8[:4]:
            for k in range(1, 31):
                if any((y + d[0] * k, x + d[1] * k) in tgt for y, x in o.pts):
                    if best is None or k < best[0]:
                        best = (k, d)
                    break
        if best:
            plans.append((best[0], o, best[1]))
    if not plans:
        return None
    m = [list(r) for r in g]
    for k0, o, d in sorted(plans, key=lambda t: t[0]):
        for y, x in o.pts:
            m[y][x] = bg
        k = 0
        while all(0 <= y + d[0] * (k + 1) < h and 0 <= x + d[1] * (k + 1) < w and m[y + d[0] * (k + 1)][x + d[1] * (k + 1)] == bg
                  for y, x in o.pts):
            k += 1
        col = tc if recolor else None
        for y, x in o.pts:
            m[y + d[0] * k][x + d[1] * k] = col if col is not None else g[y][x]
    return G(m)


def _move_all(g, tc, bg, **kw):
    """Apply _move_each_toward for every non-bg colour except tc (tc == -1: each colour toward its own)."""
    cs = sorted(set(cells(g)) - {bg, tc})
    cur = g
    any_ok = False
    for c in cs:
        z = _move_each_toward(cur, c, tc, bg, **kw)
        if z is not None:
            cur = z
            any_ok = True
        elif kw.get("delete") and tc == -1:
            # no same-colour line: delete single cells of this colour
            m = [list(r) for r in cur]
            for o in objects(cur, bg, True, False):
                if o.color == c and o.size == 1:
                    for y, x in o.pts:
                        m[y][x] = bg
            cur = G(m)
    return cur if any_ok else None


def _step_toward(g, mc, tc, bg):
    h, w = shape(g)
    mov = [(y, x) for y in range(h) for x in range(w) if g[y][x] == mc]
    tgt = [(y, x) for y in range(h) for x in range(w) if g[y][x] == tc]
    if not mov or not tgt:
        return None
    cy = sum(p[0] for p in mov) / len(mov)
    cx = sum(p[1] for p in mov) / len(mov)
    ty = sum(p[0] for p in tgt) / len(tgt)
    tx = sum(p[1] for p in tgt) / len(tgt)
    dy = (ty > cy) - (ty < cy)
    dx = (tx > cx) - (tx < cx)
    m = [list(r) for r in g]
    for y, x in mov:
        m[y][x] = bg
    for y, x in mov:
        a, b = y + dy, x + dx
        if 0 <= a < h and 0 <= b < w:
            m[a][b] = mc
    return G(m)


def move_toward(tin, tout, qs):
    if not all(shape(a) == shape(b) for a, b in zip(tin, tout)):
        return
    cols = set(cells(tin[0]))
    for a in tin[1:]:
        cols &= set(cells(a))
    import functools
    variants = [_move_toward, _move_each_toward, _step_toward]
    for d8 in (False, True):
        for rc in (False, True):
            for dl in (False, True):
                if d8 or rc or dl:
                    variants.append(functools.partial(_move_each_toward, diag8=d8, recolor=rc, delete=dl))
    for tc in sorted(cols) + [-1]:
        for d8 in (False, True):
            for rc in (False, True):
                for dl in (False, True):
                    f = lambda g, tc=tc, d8=d8, rc=rc, dl=dl: _move_all(g, tc, bg_of(g), diag8=d8, recolor=rc, delete=dl)
                    if all(f(a) == b for a, b in zip(tin, tout)):
                        preds = [f(q) for q in qs]
                        if all(p is not None for p in preds):
                            yield 9, f"toward-all:{tc}:{d8}{rc}{dl}", preds
                            return
    # several movers, each toward its own target colour
    allc = set()
    for a in tin:
        allc |= set(cells(a)) - {bg_of(a)}
    rules = []
    for mc in sorted(allc):
        for tc in sorted(allc):
            if mc == tc:
                continue
            good = True
            used = False
            for a, b in zip(tin, tout):
                if mc not in set(cells(a)):
                    continue
                z = _move_physical(a, mc, tc, bg_of(a))
                if z is None:
                    good = False
                    break
                used = True
                if {(y, x) for y, r in enumerate(z) for x, v in enumerate(r) if v == mc} != \
                        {(y, x) for y, r in enumerate(b) for x, v in enumerate(r) if v == mc}:
                    good = False
                    break
            if good and used:
                rules.append((mc, tc))
                break
    if len(rules) >= 2:
        def fm(g):
            cur = g
            for mc, tc in rules:
                if mc in set(cells(cur)):
                    z = _move_physical(cur, mc, tc, bg_of(cur))
                    if z is None:
                        return None
                    cur = z
            return cur
        if all(fm(a) == b for a, b in zip(tin, tout)):
            preds = [fm(q) for q in qs]
            if all(p is not None for p in preds):
                yield 9, f"toward-multi:{rules}", preds
                return
    for tc in sorted(cols):
        for mc in sorted(cols) + [-1]:
            if mc == tc:
                continue
            for rc in (False, True):
                f = lambda g, mc=mc, tc=tc, rc=rc: _move_physical(g, mc, tc, bg_of(g), rc)
                if all(f(a) == b for a, b in zip(tin, tout)):
                    preds = [f(q) for q in qs]
                    if all(p is not None for p in preds):
                        yield 9, f"toward-physical:{mc}->{tc}:{rc}", preds
                        return
    for mc in sorted(cols):
        for tc in sorted(cols) + [-1]:
            if mc == tc:
                continue
            for fn in (variants if tc >= 0 else variants[3:] + [_move_each_toward]):
                if all(fn(a, mc, tc, bg_of(a)) == b for a, b in zip(tin, tout)):
                    preds = [fn(q, mc, tc, bg_of(q)) for q in qs]
                    if all(p is not None for p in preds):
                        yield 9, f"toward:{getattr(fn, '__name__', 'each')}:{getattr(fn, 'keywords', '')}:{mc}->{tc}", preds
                        return


# ---------------------------------------------------------------- cell decision tables over feature subsets

FEAT_NAMES = (["v", "n", "s", "w", "e", "nw", "ne", "sw", "se"] + ["r" + str(i) for i in range(8)] +
              ["rowset", "colset", "osize", "obig", "osmall", "oborder", "enc", "ohw", "opos", "ypar", "xpar",
               "holes", "reg", "mcols", "nnb", "y", "x", "ry", "rx", "isbg", "oshape",
               "rypar", "rxpar", "rowL", "rowR", "colT", "colB", "orel", "vrank", "nb4set", "nb8set", "rowuni", "coluni", "nbobj", "y3", "x3", "mid", "inbb", "regsize", "runs", "oread", "regpar"])


def cell_features(g):
    bg = bg_of(g)
    h, w = shape(g)
    ctx = make_ctx(g, bg)
    obs = objects(g, bg, False, False)
    sizes = [o.size for o in obs]
    mx, mn = (max(sizes), min(sizes)) if sizes else (0, 0)
    rows = [frozenset(r) for r in g]
    cols = [frozenset(c) for c in T(g)]
    by = {}
    for yy, r in enumerate(g):
        for xx, v in enumerate(r):
            if v != bg:
                by.setdefault(v, []).append((yy, xx))
    bbs = {c: (min(p[0] for p in l), min(p[1] for p in l), max(p[0] for p in l), max(p[1] for p in l)) for c, l in by.items()}
    hrun = [[0] * w for _ in range(h)]
    for yy in range(h):
        x0 = 0
        while x0 < w:
            x1 = x0
            while x1 < w and g[yy][x1] == g[yy][x0]:
                x1 += 1
            for xx in range(x0, x1):
                hrun[yy][xx] = x1 - x0
            x0 = x1
    vrun = [[0] * w for _ in range(h)]
    for xx in range(w):
        y0 = 0
        while y0 < h:
            y1 = y0
            while y1 < h and g[y1][xx] == g[y0][xx]:
                y1 += 1
            for yy in range(y0, y1):
                vrun[yy][xx] = y1 - y0
            y0 = y1
    order_r = {id(o): i for i, o in enumerate(sorted(objects(g, bg, True, True), key=lambda o: (o.y0, o.x0)))}
    order_c = {id(o): i for i, o in enumerate(sorted(objects(g, bg, True, True), key=lambda o: (o.x0, o.y0)))}
    regsize = [[0] * w for _ in range(h)]
    for c, pts in color_regions(g):
        for yy, xx in pts:
            regsize[yy][xx] = len(pts)
    cc = counts(g).most_common()
    vrank = {}
    for i, (c, n) in enumerate(cc):
        vrank[c] = (min(i, 3), i == len(cc) - 1, n == 1)
    out = []
    N8 = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    for y in range(h):
        for x in range(w):
            v = g[y][x]
            nb = tuple(g[y + a][x + b] if 0 <= y + a < h and 0 <= x + b < w else -1 for a, b in N8)
            rs = tuple(_ray_first(g, y, x, a, b, bg) for a, b in N8)
            o = ctx["obj"].get((y, x))
            if o is not None:
                of = (o.size, o.size == mx, o.size == mn, o.y0 == 0 or o.x0 == 0 or o.y1 == h or o.x1 == w,
                      (o.h, o.w), (y - o.y0 == 0, y - o.y1 == -1, x - o.x0 == 0, x - o.x1 == -1), ctx["holes"](o))
                osh = (o.shape_key(), y - o.y0, x - o.x0)
                orel = ((y - o.y0) % 2, (x - o.x0) % 2)
            else:
                of = (None,) * 7
                osh = None
                orel = None
            mo = ctx["objm"].get((y, x))
            out.append((v,) + nb + rs + (rows[y], cols[x]) + of[:4] + (ctx["enc"][y][x],) + of[4:6] +
                       (y % 2, x % 2, of[6], ctx["regrank"][y][x], tuple(sorted(mo.colors)) if mo else None,
                        sum(1 for u in nb if u not in (-1, bg)), y, x, h - 1 - y, w - 1 - x, v == bg, osh,
                        (h - 1 - y) % 2, (w - 1 - x) % 2, g[y][0], g[y][w - 1], g[0][x], g[h - 1][x], orel,
                        vrank[v], frozenset(nb[:4]) - {-1}, frozenset(nb) - {-1}, len(rows[y]) == 1, len(cols[x]) == 1,
                        frozenset(ctx["obj"][(y + a, x + b)].size for a, b in N8
                                  if (y + a, x + b) in ctx["obj"] and ctx["obj"][(y + a, x + b)] is not o),
                        y % 3, x % 3, (2 * y + 1 == h, 2 * x + 1 == w),
                        frozenset(c for c, (a0, b0, a1, b1) in bbs.items() if a0 <= y <= a1 and b0 <= x <= b1),
                        regsize[y][x], (hrun[y][x] >= w - 2, vrun[y][x] >= h - 2),
                        (order_r[id(mo)] % 2, order_r[id(mo)] % 3, order_c[id(mo)] % 2, order_c[id(mo)] % 3, w >= h) if mo is not None else None,
                        (regsize[y][x] % 2, ctx["enc"][y][x])))
    return out


COLOR_FEATS = list(range(17)) + [FEAT_NAMES.index(n) for n in ("rowL", "rowR", "colT", "colB")]


def cell_tables(tin, tout, qs, deadline):
    """Find the smallest feature subset K such that each key value maps to one action, where an action
    is a constant colour or 'copy colour feature j' (identity, neighbour, ray hit, row/column edge)."""
    if not all(shape(a) == shape(b) for a, b in zip(tin, tout)):
        return
    if sum(len(a) * len(a[0]) for a in tin) > 4000:
        return
    F = [f for a in tin for f in cell_features(a)]
    Y = [v for b in tout for r in b for v in r]
    M = []
    for f, yv in zip(F, Y):
        m = 0
        for bit, j in enumerate(COLOR_FEATS):
            if f[j] == yv:
                m |= 1 << bit
        M.append(m)
    QF = [cell_features(q) for q in qs]
    nf = len(FEAT_NAMES)
    subsets = [()] + [(i,) for i in range(nf)]
    subsets += [(i, j) for i in range(nf) for j in range(i + 1, nf)]
    subsets += [(0, i, j) for i in range(1, nf) for j in range(i + 1, nf)]
    found = 0
    found_loo = 0
    seen_preds = []
    consistent = {}
    backoff_done = 0
    FULL = (1 << len(COLOR_FEATS)) - 1
    demo_of = [i for i, a in enumerate(tin) for _ in range(len(a) * len(a[0]))]

    def loo_table(sub):
        """Every demonstration must be predicted by the table learned from the other demonstrations."""
        if len(tin) < 2:
            return True
        for j in range(len(tin)):
            agg = {}
            for f, yv, m, d in zip(F, Y, M, demo_of):
                if d == j:
                    continue
                k = tuple(f[i] for i in sub)
                a = agg.get(k)
                if a is None:
                    agg[k] = [m, yv]
                else:
                    a[0] &= m
                    if a[1] != yv:
                        a[1] = None
            for f, yv, m, d in zip(F, Y, M, demo_of):
                if d != j:
                    continue
                a = agg.get(tuple(f[i] for i in sub))
                if a is None or not ((a[0] & m) or a[1] == yv):
                    return False
        return True
    for si, sub in enumerate(subsets):
        if si % 40 == 0 and time.process_time() > deadline:
            return
        agg = {}
        bad = False
        for f, yv, m in zip(F, Y, M):
            k = tuple(f[i] for i in sub)
            a = agg.get(k)
            if a is None:
                agg[k] = [m, yv]
            else:
                a[0] &= m
                if a[1] != yv:
                    a[1] = None
                if not a[0] and a[1] is None:
                    bad = True
                    break
        if bad:
            continue
        consistent[sub] = agg
        for pref in ("copy", "const"):
            def act(k, f, agg=agg):
                a = agg[k]
                if pref == "const" and a[1] is not None:
                    return a[1]
                if a[0]:
                    low = (a[0] & -a[0]).bit_length() - 1
                    return f[COLOR_FEATS[low]]
                return a[1]
            preds = []
            used_backoff = False
            parents = [p for p in consistent if p != sub and set(p) <= set(sub) and len(p) == len(sub) - 1] if len(sub) >= 2 else []
            for q, qf in zip(qs, QF):
                vals = []
                for f in qf:
                    k = tuple(f[i] for i in sub)
                    if k not in agg:
                        # back off to a consistent smaller subset that has seen this case
                        v = None
                        if backoff_done < 2:
                            for p in parents:
                                kp = tuple(f[i] for i in p)
                                if kp in consistent[p]:
                                    v = act(kp, f, consistent[p])
                                    break
                        if v is None:
                            bad = True
                            break
                        used_backoff = True
                        vals.append(v)
                        continue
                    v = act(k, f)
                    if v is None or not (0 <= v <= 9):
                        bad = True
                        break
                    vals.append(v)
                if bad:
                    break
                w = len(q[0])
                preds.append(tuple(tuple(vals[i:i + w]) for i in range(0, len(vals), w)))
            if bad:
                break
            if preds in seen_preds:
                continue
            seen_preds.append(preds)
            if used_backoff:
                backoff_done += 1
                yield 58 + len(sub), "table-backoff:" + pref + ":" + "+".join(FEAT_NAMES[i] for i in sub), preds
                continue
            lo = loo_table(sub)
            yield 17 + len(sub) + (0 if lo else 3), "table:" + pref + ":" + "+".join(FEAT_NAMES[i] for i in sub), preds
            found += 1
            found_loo += lo
        if (found >= 2 and found_loo) or found >= 4:
            return


# ---------------------------------------------------------------- templates: copy a key shape onto markers

def _pick_template(g, tsel, bg):
    if tsel == "panel":
        lay = _panel_layout(g)
        if not lay:
            return None
        sep, rs, cs = lay
        cand = []
        for a, b in rs:
            for x0, x1 in cs:
                pts = [(y, x) for y in range(a, b) for x in range(x0, x1) if g[y][x] not in (bg, sep)]
                if pts:
                    cand.append(pts)
        if len(cand) < 2:
            return None
        cand.sort(key=lambda pts: -len({g[y][x] for y, x in pts}))
        if len({g[y][x] for y, x in cand[0]}) == len({g[y][x] for y, x in cand[1]}):
            return None
        return Obj(g, cand[0], bg)
    obs = objects(g, bg, not tsel.endswith("4"), True)
    tsel = tsel.rstrip("4")
    if tsel == "multi":
        c = [o for o in obs if len(o.colors) > 1]
        return c[0] if len(c) == 1 else None
    if tsel == "largest":
        s = sorted(obs, key=lambda o: -o.size)
        return s[0] if len(s) > 1 and s[0].size > s[1].size else None
    if tsel == "rarecolor":
        cnt = Counter(o.color for o in obs)
        c = [o for o in obs if cnt[o.color] == 1]
        return c[0] if len(c) == 1 else None
    if tsel == "framed":  # the single object inside a hollow single-colour frame
        found = []
        for f in obs:
            if len(f.colors) != 1 or f.size >= f.h * f.w:
                continue
            inside = [o for o in obs if o is not f and f.y0 < o.y0 and f.x0 < o.x0 and f.y1 > o.y1 and f.x1 > o.x1]
            if len(inside) == 1:
                found.append(inside[0])
        return found[0] if len(found) == 1 else None
    return None


def _template_apply(g, tsel, mode, keep, m):
    bg = bg_of(g)
    t = _pick_template(g, tsel, bg)
    if t is None:
        return None
    h, w = shape(g)
    out = [list(r) for r in g]
    tm = t.mask()
    if not keep:
        for y, x in t.pts:
            out[y][x] = bg
    did = False
    if mode == "replace":  # same-size single-colour blocks of colour m become the template
        for o in objects(g, bg, False, False):
            if o is t or o.color != m or (o.h, o.w) != (t.h, t.w) or o.size != o.h * o.w:
                continue
            for dy in range(t.h):
                for dx in range(t.w):
                    out[o.y0 + dy][o.x0 + dx] = tm[dy][dx] if tm[dy][dx] != bg else bg
            did = True
    elif mode == "center":  # template centred on every pixel of colour m (pixel removed)
        if t.h % 2 == 0 or t.w % 2 == 0:
            return None
        cy, cx = t.h // 2, t.w // 2
        for y in range(h):
            for x in range(w):
                if g[y][x] == m and (y, x) not in set(t.pts):
                    out[y][x] = bg
                    for dy in range(t.h):
                        for dx in range(t.w):
                            a, b = y - cy + dy, x - cx + dx
                            if 0 <= a < h and 0 <= b < w and tm[dy][dx] != bg:
                                out[a][b] = tm[dy][dx]
                    did = True
    elif mode == "anchor":  # template cell of colour m lands on each pixel of colour m
        anc = [(y - t.y0, x - t.x0) for y, x in t.pts if g[y][x] == m]
        if len(anc) != 1:
            return None
        ay, ax = anc[0]
        tp = set(t.pts)
        for y in range(h):
            for x in range(w):
                if g[y][x] == m and (y, x) not in tp:
                    for dy in range(t.h):
                        for dx in range(t.w):
                            a, b = y - ay + dy, x - ax + dx
                            if 0 <= a < h and 0 <= b < w and tm[dy][dx] != bg:
                                out[a][b] = tm[dy][dx]
                    did = True
    elif mode in ("recolor", "recolor8"):  # single-colour objects with the template's shape take its colours
        tp = set(t.pts)
        for o in objects(g, bg, True, False):
            if o.size != t.size or tp & set(o.pts):
                continue
            for V in (VIEWS if mode == "recolor8" else VIEWS[:1]):
                vm = V(tm)
                if shape(vm) != (o.h, o.w):
                    continue
                if {(y, x) for y, r in enumerate(vm) for x, v in enumerate(r) if v != bg} == {(y - o.y0, x - o.x0) for y, x in o.pts}:
                    for y, x in o.pts:
                        out[y][x] = vm[y - o.y0][x - o.x0]
                    did = True
                    break
    return G(out) if did else None


def templates(tin, tout, qs):
    if not all(shape(a) == shape(b) for a, b in zip(tin, tout)):
        return
    cols = set(range(10))
    for a in tin:
        cols &= set(cells(a))
    for tsel in ("multi", "multi4", "rarecolor", "framed", "largest", "panel"):
        for mode in ("replace", "center", "anchor", "recolor", "recolor8"):
            for keep in (True, False):
                for m in (sorted(cols) if not mode.startswith("recolor") else [None]):
                    if all(_template_apply(a, tsel, mode, keep, m) == b for a, b in zip(tin, tout)):
                        preds = [_template_apply(q, tsel, mode, keep, m) for q in qs]
                        if all(p is not None for p in preds):
                            yield 9, f"template:{tsel}:{mode}:{keep}:{m}", preds
                            return


# ---------------------------------------------------------------- translations learned per colour

def translate(tin, tout, qs):
    """Objects of colour c move by a vector that is constant, or a multiple of their own size."""
    if not all(shape(a) == shape(b) for a, b in zip(tin, tout)):
        return
    cols = set()
    for a, b in zip(tin, tout):
        cols |= {c for c in set(cells(a)) if c != bg_of(a)}
    def apply(g, rules):
        bg = bg_of(g)
        h, w = shape(g)
        m = [list(r) for r in g]
        moves = []
        for o in objects(g, bg, True, False):
            r = rules.get(o.color)
            if r is None:
                continue
            kind, a, b = r
            dy, dx = (a, b) if kind == "const" else ((a * o.h, b * o.w) if kind == "size" else (a * o.size, b * o.size))
            moves.append((o, dy, dx))
        for o, dy, dx in moves:
            for y, x in o.pts:
                m[y][x] = bg
        for o, dy, dx in moves:
            for y, x in o.pts:
                p, q = y + dy, x + dx
                if 0 <= p < h and 0 <= q < w:
                    m[p][q] = g[y][x]
        return G(m)
    # infer a vector per colour from the first pair containing it: compare colour bboxes
    from .g import bbox
    rules = {}
    a0 = None
    for c in sorted(cols):
        for a, b in zip(tin, tout):
            pa = [(y, x) for y, r in enumerate(a) for x, v in enumerate(r) if v == c]
            pb = [(y, x) for y, r in enumerate(b) for x, v in enumerate(r) if v == c]
            if not pa:
                continue
            if len(pa) == len(pb):
                ya, xa, _, _ = bbox(pa)
                yb, xb, _, _ = bbox(pb)
                rules[c] = (a, 0, yb - ya, xb - xa)
            break
    moving = {c: r for c, r in rules.items() if r[2] or r[3]}
    if not moving:
        return
    vecs = {(r[2], r[3]) for r in moving.values()}
    if len(vecs) == 1:  # one vector for every colour, including colours first seen in the tests
        v = vecs.pop()
        for c in range(10):
            if c not in rules:
                rules[c] = (None, 0, v[0], v[1])
    rules = {c: r for c, r in rules.items() if r[2] or r[3]}
    for kind in ("const", "size", "count"):
        rr = {}
        for c, (src, _, dy, dx) in rules.items():
            if kind == "const":
                rr[c] = ("const", dy, dx)
            else:
                a0 = src
                if a0 is None:
                    continue
                obs = [o for o in objects(a0, bg_of(a0), True, False) if o.color == c]
                if not obs or len({(o.h, o.w, o.size) for o in obs}) != 1:
                    continue
                hh, ww = (obs[0].h, obs[0].w) if kind == "size" else (obs[0].size, obs[0].size)
                if dy % hh or dx % ww:
                    continue
                rr[c] = (kind, dy // hh, dx // ww)
        if rr and all(apply(a, rr) == b for a, b in zip(tin, tout)):
            yield 9, f"translate:{kind}:{sorted(rr.items())}", [apply(q, rr) for q in qs]
            return


# ---------------------------------------------------------------- panel-level action tables

def _panel_layout(g):
    sp = split_lines(g)
    if not sp:
        return None
    c, rows, cols = sp
    from .g import segments
    rs, cs = segments(len(g), rows), segments(len(g[0]), cols)
    if len(rs) * len(cs) < 2:
        return None
    return c, rs, cs


def panel_tables(tin, tout, qs):
    if not all(shape(a) == shape(b) for a, b in zip(tin, tout)):
        return
    def parse(g):
        lay = _panel_layout(g)
        if not lay:
            return None
        sep, rs, cs = lay
        ps = []
        for i, (a, b) in enumerate(rs):
            for j, (x0, x1) in enumerate(cs):
                ps.append(((i, j, len(rs), len(cs)), (a, x0, b, x1), crop(g, a, x0, b, x1)))
        return sep, ps
    def nonbg(p, sep):
        return sum(1 for r in p for v in r if v != 0 and v != sep)
    def feats(sep, ps):
        n = [nonbg(p, sep) for _, _, p in ps]
        cnt = Counter(p for _, _, p in ps)
        out = []
        for (pos, box, p), k in zip(ps, n):
            i, j, R, C = pos
            out.append((i, j, (i == 0, i == R - 1, j == 0, j == C - 1), i - j == 0, i + j == R - 1, k == 0, k == max(n), k == min(n),
                        frozenset(v for r in p for v in r if v not in (0, sep)), cnt[p] == 1, k,
                        (i * 2 + 1 == R, j * 2 + 1 == C)))
        return out
    NF = 12
    def actions(p, ps, sep, tp, fs, pos):
        """Possible actions that turn input panel p into target tp."""
        acts = set()
        if tp == p:
            acts.add(("keep",))
        vals = set(v for r in tp for v in r)
        if len(vals) == 1:
            acts.add(("fill", vals.pop()))
        n = [nonbg(q, sep) for _, _, q in ps]
        cnt = Counter(q for _, _, q in ps)
        for name, idx in (("max", max(range(len(ps)), key=lambda i: n[i])), ("min", min(range(len(ps)), key=lambda i: n[i]))):
            if n.count(n[idx]) == 1 and ps[idx][2] == tp:
                acts.add(("copy", name))
        u = [q for _, _, q in ps if cnt[q] == 1]
        if len(u) == 1 and u[0] == tp:
            acts.add(("copy", "unique"))
        mc = Counter(v for r in p for v in r if v not in (0, sep)).most_common(1)
        if mc and all(v == mc[0][0] for r in tp for v in r):
            acts.add(("fillown",))
        for vi in range(8):
            if VIEWS[vi](ps[0][2]) == tp:
                acts.add(("view0", vi))
        i, j = pos[:2]
        for name, idx in (("max", max(range(len(ps)), key=lambda i: n[i])), ("min", min(range(len(ps)), key=lambda i: n[i]))):
            sel = ps[idx][2]
            if n.count(n[idx]) == 1 and i is not None and i < len(sel) and j < len(sel[0]):
                c = sel[i][j]
                if all(v == c for r in tp for v in r):
                    acts.add(("cellof", name))
        return acts
    data = []
    for a, b in zip(tin, tout):
        pa, pb = parse(a), parse(b)
        if not pa or not pb or len(pa[1]) != len(pb[1]):
            return
        sep, ps = pa
        fs = feats(sep, ps)
        acts = [actions(p, ps, sep, tp, fs, pos) for (pos, _, p), (_, _, tp) in zip(ps, pb[1])]
        if any(not x for x in acts):
            return
        data.append((fs, acts))
    qdata = []
    for q in qs:
        pq = parse(q)
        if not pq:
            return
        qdata.append((q, pq, feats(*pq)))
    subsets = [()] + [(i,) for i in range(NF)] + [(i, j) for i in range(NF) for j in range(i + 1, NF)]
    for sub in subsets:
        agg = {}
        for fs, acts in data:
            for f, ac in zip(fs, acts):
                k = tuple(f[i] for i in sub)
                agg[k] = agg[k] & ac if k in agg else set(ac)
        if any(not v for v in agg.values()):
            continue
        preds = []
        for q, (sep, ps), fs in qdata:
            m = [list(r) for r in q]
            n = [nonbg(p, sep) for _, _, p in ps]
            cnt = Counter(p for _, _, p in ps)
            for (pos, box, p), f in zip(ps, fs):
                k = tuple(f[i] for i in sub)
                if k not in agg:
                    preds = None
                    break
                act = sorted(agg[k])[0]
                a0, x0, b0, x1 = box
                if act[0] == "keep":
                    continue
                if act[0] == "fill":
                    newp = full(b0 - a0, x1 - x0, act[1])
                elif act[0] == "cellof":
                    idx = (max if act[1] == "max" else min)(range(len(ps)), key=lambda i: n[i])
                    sel = ps[idx][2]
                    i, j = pos[:2]
                    if i >= len(sel) or j >= len(sel[0]):
                        preds = None
                        break
                    newp = full(b0 - a0, x1 - x0, sel[i][j])
                elif act[0] == "view0":
                    newp = VIEWS[act[1]](ps[0][2])
                    if shape(newp) != (b0 - a0, x1 - x0):
                        preds = None
                        break
                elif act[0] == "fillown":
                    mc = Counter(v for r in p for v in r if v not in (0, sep)).most_common(1)
                    newp = full(b0 - a0, x1 - x0, mc[0][0] if mc else 0)
                else:
                    if act[1] == "unique":
                        u = [qq for _, _, qq in ps if cnt[qq] == 1]
                        if len(u) != 1:
                            preds = None
                            break
                        newp = u[0]
                    else:
                        idx = (max if act[1] == "max" else min)(range(len(ps)), key=lambda i: n[i])
                        newp = ps[idx][2]
                    if shape(newp) != (b0 - a0, x1 - x0):
                        preds = None
                        break
                for dy in range(b0 - a0):
                    for dx in range(x1 - x0):
                        m[a0 + dy][x0 + dx] = newp[dy][dx]
            if preds is None:
                break
            preds.append(G(m))
        if preds:
            yield 15, "panels:" + str(sub), preds
            return


def extend_inplace(tin, tout, qs):
    """Same-size outputs: continue the pattern in the content's bounding box over the rest of the grid
    (everything, only to the right/below, or only the background cells), using the smallest lattice."""
    if not all(shape(a) == shape(b) for a, b in zip(tin, tout)):
        return
    def make(g, mode):
        bg = bg_of(g)
        bb = nonbg_bbox(g, bg)
        if not bb:
            return None
        y0, x0, y1, x1 = bb
        h, w = shape(g)
        if mode == "outside":
            unk = lambda y, x: not (y0 <= y < y1 and x0 <= x < x1)
        elif mode == "right":
            unk = lambda y, x: x >= x1
        elif mode == "down":
            unk = lambda y, x: y >= y1
        elif mode == "up":
            unk = lambda y, x: y < y0
        elif mode == "left":
            unk = lambda y, x: x < x0
        else:
            unk = lambda y, x: g[y][x] == bg
        return _period_fill(g, unk)
    for mode in ("outside", "right", "down", "up", "left", "bg"):
        if all(make(a, mode) == b for a, b in zip(tin, tout)):
            preds = [make(q, mode) for q in qs]
            if all(p is not None for p in preds):
                yield 12, "extend-inplace:" + mode, preds
                return


# ---------------------------------------------------------------- fixed cell remapping (same-size grids)

def remap(tin, tout, qs):
    """Every output cell copies a fixed input cell (learned), for tasks whose grids all share one size."""
    shapes_in = {shape(a) for a in tin} | {shape(q) for q in qs}
    shapes_out = {shape(b) for b in tout}
    if len(shapes_in) != 1 or len(shapes_out) != 1 or len(tin) < 2:
        return
    (h, w), = shapes_in
    (H, W), = shapes_out
    if h * w * H * W > 40000:
        return
    src = {}
    for Y in range(H):
        for X in range(W):
            opts = [(y, x) for y in range(h) for x in range(w)
                    if all(a[y][x] == b[Y][X] for a, b in zip(tin, tout))]
            if not opts:
                return
            # prefer the same position, then the closest
            opts.sort(key=lambda p: (abs(p[0] - Y) + abs(p[1] - X)))
            # require the choice to be informative: the source cell must vary across demos or match a constant output
            src[Y, X] = opts[0]
    preds = [tuple(tuple(q[src[Y, X][0]][src[Y, X][1]] for X in range(W)) for Y in range(H)) for q in qs]
    yield 30, "remap", preds


# ---------------------------------------------------------------- per-object action tables

_OBJ_FEATS_RAW = ["color", "size", "h", "w", "ncol", "border", "holes", "symlr", "symud", "big", "small", "shape", "colcount",
                  "uniqshape", "uniqcolor", "rank", "rrank"]
# general features first, so that the first consistent key is the most general one
OBJ_FEATS = ["color", "rank", "rrank", "big", "small", "border", "holes", "ncol", "symlr", "symud", "uniqshape", "uniqcolor",
             "colcount", "h", "w", "size", "shape"]
_OBJ_PERM = [_OBJ_FEATS_RAW.index(n) for n in OBJ_FEATS]


def _obj_rows(g, diag, multi):
    bg = bg_of(g)
    obs = objects(g, bg, diag, multi)
    if not obs or len(obs) > 40:
        return None
    sizes = [o.size for o in obs]
    shapes = Counter(o.shape_key() for o in obs)
    colc = Counter(o.color for o in obs)
    us = sorted(set(sizes), reverse=True)
    rows = []
    for o in obs:
        f = obj_features(o, obs, g)
        raw = (o.color, o.size, o.h, o.w, len(o.colors), f["border"], f["holes"], f["symlr"], f["symud"],
               o.size == max(sizes), o.size == min(sizes), o.shape_key(), colc[o.color],
               shapes[o.shape_key()] == 1, colc[o.color] == 1, us.index(o.size), len(us) - 1 - us.index(o.size))
        rows.append((o, tuple(raw[i] for i in _OBJ_PERM)))
    return bg, rows


def _derived_colors(o, bg):
    """Colours an object could take from its surroundings: adjacent other colour, colour in its columns/rows."""
    g = o.g
    h, w = shape(g)
    own = set(o.colors)
    pts = set(o.pts)
    adj = Counter()
    for y, x in o.pts:
        for a in (-1, 0, 1):
            for b2 in (-1, 0, 1):
                p, q = y + a, x + b2
                if 0 <= p < h and 0 <= q < w and (p, q) not in pts and g[p][q] not in own and g[p][q] != bg:
                    adj[g[p][q]] += 1
    col = Counter(g[y][x] for x in range(o.x0, o.x1) for y in range(h) if (y, x) not in pts and g[y][x] not in own and g[y][x] != bg)
    row = Counter(g[y][x] for y in range(o.y0, o.y1) for x in range(w) if (y, x) not in pts and g[y][x] not in own and g[y][x] != bg)
    out = {}
    for name, c in (("adj", adj), ("col", col), ("row", row)):
        m = c.most_common(2)
        if m and (len(m) == 1 or m[0][1] > m[1][1]):
            out[name] = m[0][0]
    out.update(_relation_colors(o, bg))
    return out


_REL_CACHE = {}


def _relation_colors(o, bg):
    """Colours an object could read from its relations to other objects (rules read from the grid):
    the nearest other object, another object of the same shape (a legend pair), the smallest object whose
    box contains it."""
    key = (o.g, bg, o.pts[0], o.size)
    r = _REL_CACHE.get(key)
    if r is not None:
        return r
    if len(_REL_CACHE) > 4000:
        _REL_CACHE.clear()
    others = [p for p in objects(o.g, bg, True, False) if p.pts[0] not in o.pts and p.color != o.color]
    r = {}
    if others and len(others) <= 40:
        ds = []
        for p in others:
            d = min(max(abs(a - c), abs(b - e)) for a, b in o.pts for c, e in p.pts) if o.size * p.size <= 400 else \
                max(abs((o.y0 + o.y1) - (p.y0 + p.y1)), abs((o.x0 + o.x1) - (p.x0 + p.x1))) // 2
            ds.append((d, p.color))
        ds.sort()
        if len(ds) == 1 or ds[0][0] < ds[1][0] or ds[0][1] == ds[1][1]:
            r["near"] = ds[0][1]
        sk = o.shape_key()
        same = {p.color for p in others if p.shape_key() == sk}
        if len(same) == 1:
            r["twin"] = same.pop()
        # a key elsewhere: other objects of my colour, and the colour they touch (a legend entry)
        g = o.g
        H, W = len(g), len(g[0])
        mates = [p for p in objects(g, bg, True, False) if p.color == o.color and p.pts[0] not in o.pts]
        touch = set()
        for p in mates:
            for a, b in p.pts:
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    y, x = a + dy, b + dx
                    if 0 <= y < H and 0 <= x < W and g[y][x] not in (bg, o.color):
                        touch.add(g[y][x])
        if len(touch) == 1:
            r["key"] = touch.pop()
        encl = [p for p in others if p.y0 <= o.y0 and p.x0 <= o.x0 and p.y1 >= o.y1 and p.x1 >= o.x1 and p.size > o.size]
        if encl:
            r["inside"] = min(encl, key=lambda p: (p.y1 - p.y0) * (p.x1 - p.x0)).color
    _REL_CACHE[key] = r
    return r


def _obj_actions(o, b, bg):
    acts = set()
    vals = [b[y][x] for y, x in o.pts]
    if len(set(vals)) == 1 and vals[0] != bg:
        for name, c in _derived_colors(o, bg).items():
            if c == vals[0]:
                acts.add(("recolor_from", name))
    if all(v == o.g[y][x] for v, (y, x) in zip(vals, o.pts)):
        acts.add(("keep",))
    if all(v == bg for v in vals):
        acts.add(("delete",))
    if len(set(vals)) == 1 and vals[0] != bg:
        acts.add(("recolor", vals[0]))
    H, W = shape(b)
    if o.size <= 40:
        for dy in range(-6, 7):
            for dx in range(-6, 7):
                if (dy or dx) and all(0 <= y + dy < H and 0 <= x + dx < W and b[y + dy][x + dx] == o.g[y][x] for y, x in o.pts):
                    acts.add(("move", dy, dx))
    # slide in a direction until resting against the border or something in the output (stacking),
    # keeping or changing colour
    H0, W0 = shape(b)
    own = set(o.pts)
    for di, (dy, dx) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
        for k in range(1, 31):
            dst = [(y + k * dy, x + k * dx) for y, x in o.pts]
            if any(not (0 <= y < H0 and 0 <= x < W0) for y, x in dst):
                break
            vals2 = [b[y][x] for y, x in dst]
            if any(v == bg for v in vals2):
                continue
            dset = set(dst)
            rest = [(y + dy, x + dx) for y, x in dst if (y + dy, x + dx) not in dset]
            if not all(not (0 <= y < H0 and 0 <= x < W0) or b[y][x] != bg for y, x in rest):
                continue
            if all(v == o.g[y][x] for v, (y, x) in zip(vals2, o.pts)):
                acts.add(("slide", di, None))
            elif len(set(vals2)) == 1:
                acts.add(("slide", di, vals2[0]))
            break
    region = crop(b, o.y0, o.x0, o.y1, o.x1)
    m = o.mask()
    for vi in range(1, 8):
        z = VIEWS[vi](m)
        if shape(z) == shape(region) and all(z[y][x] == region[y][x] for y in range(len(z)) for x in range(len(z[0])) if z[y][x] != bg):
            if z != m:
                acts.add(("view", vi))
    return acts


def _slide_dist(o, dy, dx, bg):
    g = o.g
    H, W = shape(g)
    own = set(o.pts)
    k = 0
    while True:
        nxt = [(y + (k + 1) * dy, x + (k + 1) * dx) for y, x in o.pts]
        if any(not (0 <= y < H and 0 <= x < W) or ((y, x) not in own and g[y][x] != bg) for y, x in nxt):
            return k
        k += 1
        if k > 30:
            return 0


def _obj_render(g, bg, plan):
    out = [list(r) for r in g]
    H, W = shape(g)
    plan = list(plan)
    sliders = [(o, act) for o, act in plan if act[0] == "slide"]
    if sliders:
        # physical stacking: objects nearest the wall move first; each stops at the border or at
        # anything already in the grid
        for o, act in sliders:
            for y, x in o.pts:
                out[y][x] = bg
        D = ((1, 0), (-1, 0), (0, 1), (0, -1))

        def lead(oa):
            dy, dx = D[oa[1][1]]
            return -max(y * dy + x * dx for y, x in oa[0].pts)
        for o, act in sorted(sliders, key=lead):
            dy, dx = D[act[1]]
            k = 0
            while all(0 <= y + (k + 1) * dy < H and 0 <= x + (k + 1) * dx < W and out[y + (k + 1) * dy][x + (k + 1) * dx] == bg
                      for y, x in o.pts):
                k += 1
            for y, x in o.pts:
                out[y + k * dy][x + k * dx] = g[y][x] if act[2] is None else act[2]
    for o, act in plan:
        if act[0] == "move":
            for y, x in o.pts:
                out[y][x] = bg
    for o, act in plan:
        if act[0] == "move":
            for y, x in o.pts:
                if 0 <= y + act[1] < H and 0 <= x + act[2] < W:
                    out[y + act[1]][x + act[2]] = g[y][x]
    for o, act in plan:
        if act[0] == "delete":
            for y, x in o.pts:
                out[y][x] = bg
        elif act[0] == "recolor":
            for y, x in o.pts:
                out[y][x] = act[1]
        elif act[0] == "recolor_from":
            c = _derived_colors(o, bg).get(act[1])
            if c is None:
                return None
            for y, x in o.pts:
                out[y][x] = c
        elif act[0] == "view":
            for y, x in o.pts:
                out[y][x] = bg
            z = VIEWS[act[1]](o.mask())
            for dy, r in enumerate(z):
                for dx, v in enumerate(r):
                    if v != bg:
                        out[o.y0 + dy][o.x0 + dx] = v
    return G(out)


def object_tables(tin, tout, qs):
    if not all(shape(a) == shape(b) for a, b in zip(tin, tout)):
        return
    nf = len(OBJ_FEATS)
    subsets = [()] + [(i,) for i in range(nf)] + [(i, j) for i in range(nf) for j in range(i + 1, nf)]
    weak = []
    for diag, multi in ((False, False), (True, False), (True, True)):
        data = []
        okk = True
        for a, b in zip(tin, tout):
            r = _obj_rows(a, diag, multi)
            if r is None:
                okk = False
                break
            bg, rows = r
            acts = [_obj_actions(o, b, bg) for o, f in rows]
            if any(not x for x in acts):
                okk = False
                break
            data.append((a, b, bg, rows, acts))
        if not okk:
            continue
        qrows = [_obj_rows(q, diag, multi) for q in qs]
        if any(r is None for r in qrows):
            continue
        for sub in subsets:
            agg = {}
            for a, b, bg, rows, acts in data:
                for (o, f), ac in zip(rows, acts):
                    k = tuple(f[i] for i in sub)
                    agg[k] = agg[k] & ac if k in agg else set(ac)
            if any(not v for v in agg.values()):
                continue
            if all(v == {("keep",)} or ("keep",) in v for v in agg.values()):
                continue
            pick = {k: sorted(v)[0] for k, v in agg.items()}
            # every non-object cell must already be right
            if not all(_obj_render(a, bg, [(o, pick[tuple(f[i] for i in sub)]) for o, f in rows]) == b
                       for a, b, bg, rows, acts in data):
                continue
            preds = []
            for q, (bg, rows) in zip(qs, qrows):
                ks = [tuple(f[i] for i in sub) for o, f in rows]
                if any(k not in pick for k in ks):
                    preds = None
                    break
                preds.append(_obj_render(q, bg, [(o, pick[k]) for (o, f), k in zip(rows, ks)]))
            if preds:
                # leave-one-demo-out: each demonstration's objects must be decided by the other demonstrations
                lo = len(data) >= 2
                for j in range(len(data)) if lo else ():
                    aggj = {}
                    for i, (a, b, bg, rows, acts) in enumerate(data):
                        if i == j:
                            continue
                        for (o, f), ac in zip(rows, acts):
                            k = tuple(f[i2] for i2 in sub)
                            aggj[k] = aggj[k] & ac if k in aggj else set(ac)
                    for (o, f), ac in zip(data[j][3], data[j][4]):
                        k = tuple(f[i2] for i2 in sub)
                        if k not in aggj or not (aggj[k] & ac):
                            lo = False
                            break
                    if not lo:
                        break
                if lo:
                    yield 16, f"objtable:{diag}{multi}:" + "+".join(OBJ_FEATS[i] for i in sub), preds
                    return
                if not weak:
                    weak.append(1)
                    yield 19, f"objtable-weak:{diag}{multi}:" + "+".join(OBJ_FEATS[i] for i in sub), preds


# ---------------------------------------------------------------- panel lift: solve on the grid of panels

def _lift(g):
    lay = _panel_layout(g)
    if not lay:
        return None
    sep, rs, cs = lay
    small = []
    for a, b in rs:
        row = []
        for x0, x1 in cs:
            c = Counter(g[y][x] for y in range(a, b) for x in range(x0, x1) if g[y][x] != sep)
            mc = [v for v, n in c.most_common() if v != 0]
            row.append(mc[0] if mc else 0)
        small.append(tuple(row))
    return G(small), (sep, rs, cs)


def _unlift(g, small_old, small_new, lay):
    sep, rs, cs = lay
    m = [list(r) for r in g]
    for i, (a, b) in enumerate(rs):
        for j, (x0, x1) in enumerate(cs):
            if small_new[i][j] != small_old[i][j]:
                for y in range(a, b):
                    for x in range(x0, x1):
                        m[y][x] = small_new[i][j]
    return G(m)


def panel_lift(tin, tout, qs, deadline):
    if not all(shape(a) == shape(b) for a, b in zip(tin, tout)):
        return
    L = [_lift(a) for a in tin]
    LQ = [_lift(q) for q in qs]
    if any(x is None for x in L + LQ):
        return
    LO = [_lift(b) for b in tout]
    if any(x is None for x in LO):
        return
    sin = [x[0] for x in L]
    sout = [x[0] for x in LO]
    sq = [x[0] for x in LQ]
    if any(shape(a) != shape(b) for a, b in zip(sin, sout)) or sin == sout:
        return
    def finish(name, small_preds):
        if any(shape(p) != shape(s) for p, s in zip(small_preds, sq)):
            return None
        return [_unlift(q, s, p, lay) for q, s, p, (_, lay) in zip(qs, sq, small_preds, LQ)]
    # verify the lift round-trips the demonstrations
    if not all(_unlift(a, s, so, lay) == b for a, s, so, (_, lay), b in zip(tin, sin, sout, L, tout)):
        return
    from .search import search as tsearch
    for cost, path, preds in tsearch(sin, sout, sq, budget=max(0.2, deadline - time.process_time()), max_depth=2):
        r = finish(">".join(path), preds)
        if r:
            yield 14, "panel-lift:search:" + ">".join(path), r
            return
    for pri, m, preds in cell_tables(sin, sout, sq, deadline):
        r = finish(m, preds)
        if r:
            yield 14, "panel-lift:" + m, r
            return


def obj_stamps_ref(tin, tout, qs):
    """Each (multi-colour) object paints cells around it; each painted offset copies the colour of a fixed
    cell of the object (or a constant). Objects are grouped by their shape."""
    if not all(shape(a) == shape(b) for a, b in zip(tin, tout)):
        return
    for R in (1, 2, 3):
        for r in _obj_stamps_ref(tin, tout, qs, R):
            yield r
            return


def _obj_stamps_ref(tin, tout, qs, R):
    groups = {}
    for a, b in zip(tin, tout):
        bg = bg_of(a)
        h, w = shape(a)
        for o in objects(a, bg, True, True):
            if o.size > 12:
                return
            key = o.shape_key()
            rel = sorted((y - o.y0, x - o.x0) for y, x in o.pts)
            cols = [a[o.y0 + dy][o.x0 + dx] for dy, dx in rel]
            info = groups.setdefault(key, {})
            for dy in range(-R, o.h + R):
                for dx in range(-R, o.w + R):
                    y, x = o.y0 + dy, o.x0 + dx
                    if not (0 <= y < h and 0 <= x < w) or a[y][x] != bg:
                        continue
                    v = b[y][x]
                    opts = {("c", v)} | {("ref", i) for i, c in enumerate(cols) if c == v}
                    if v == bg:
                        opts = {("bg",)}
                    info[(dy, dx)] = info[(dy, dx)] & opts if (dy, dx) in info else opts
    plan = {}
    for key, info in groups.items():
        p = {}
        for d, opts in info.items():
            if not opts:
                return
            if ("bg",) in opts:
                continue
            refs = sorted(o for o in opts if o[0] == "ref")
            p[d] = refs[0] if refs else sorted(opts)[0]
        plan[key] = p
    if not any(plan.values()):
        return
    def f(g):
        bg = bg_of(g)
        h, w = shape(g)
        m = [list(r) for r in g]
        for o in objects(g, bg, True, True):
            p = plan.get(o.shape_key())
            if p is None:
                return None
            rel = sorted((y - o.y0, x - o.x0) for y, x in o.pts)
            cols = [g[o.y0 + dy][o.x0 + dx] for dy, dx in rel]
            for (dy, dx), act in p.items():
                y, x = o.y0 + dy, o.x0 + dx
                if 0 <= y < h and 0 <= x < w and g[y][x] == bg:
                    m[y][x] = cols[act[1]] if act[0] == "ref" else act[1]
        return G(m)
    if all(f(a) == b for a, b in zip(tin, tout)):
        preds = [f(q) for q in qs]
        if all(p is not None for p in preds):
            yield 13, f"objstamp-ref:{R}", preds
