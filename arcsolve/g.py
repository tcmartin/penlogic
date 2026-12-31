"""Grid primitives. A grid is a tuple of tuples of ints 0-9 (values >9 are placeholders)."""
from collections import Counter


def G(g):
    return tuple(tuple(r) for r in g)


def shape(g):
    return (len(g), len(g[0])) if g and g[0] else (0, 0)


def ok(g):
    return g is not None and len(g) > 0 and len(g[0]) > 0 and len(g) <= 30 and len(g[0]) <= 30


def cells(g):
    return [v for r in g for v in r]


def counts(g):
    return Counter(v for r in g for v in r)


_BG = {}


def bg_of(g):
    r = _BG.get(g)
    if r is None:
        if len(_BG) > 5000:
            _BG.clear()
        r = _BG[g] = _bg_of(g)
    return r


def _bg_of(g):
    c = counts(g)
    if c.get(0, 0) * 1.0 >= 0.2 * sum(c.values()) or not c:
        return 0
    return c.most_common(1)[0][0]


def mostc(g):
    return counts(g).most_common(1)[0][0]


def full(h, w, v=0):
    return tuple((v,) * w for _ in range(h))


def T(g):
    return tuple(zip(*g))


def fliplr(g):
    return tuple(r[::-1] for r in g)


def flipud(g):
    return g[::-1]


def rot90(g):  # clockwise
    return tuple(zip(*g[::-1]))


def rot180(g):
    return tuple(r[::-1] for r in g[::-1])


def rot270(g):
    return tuple(zip(*g))[::-1]


def antiT(g):
    return rot180(T(g))


VIEWS = [lambda g: g, rot90, rot180, rot270, fliplr, flipud, T, antiT]
INV_VIEWS = [lambda g: g, rot270, rot180, rot90, fliplr, flipud, T, antiT]


def crop(g, y0, x0, y1, x1):  # inclusive-exclusive
    return tuple(r[x0:x1] for r in g[y0:y1])


def bbox(pts):
    ys = [p[0] for p in pts]
    xs = [p[1] for p in pts]
    return min(ys), min(xs), max(ys) + 1, max(xs) + 1


def nonbg_bbox(g, bg):
    pts = [(y, x) for y, r in enumerate(g) for x, v in enumerate(r) if v != bg]
    return bbox(pts) if pts else None


def paint_pts(g, pts, v):
    m = [list(r) for r in g]
    for y, x in pts:
        m[y][x] = v
    return G(m)


def recolor(g, mp):
    return tuple(tuple(mp.get(v, v) for v in r) for r in g)


def components(g, bg=0, diag=False, multi=False):
    """Connected components of non-bg cells. Returns list of dicts {pts: frozenset, colors: Counter}."""
    h, w = shape(g)
    seen = [[False] * w for _ in range(h)]
    out = []
    nb = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if diag:
        nb += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    for y in range(h):
        for x in range(w):
            if seen[y][x] or g[y][x] == bg:
                continue
            c = g[y][x]
            stack = [(y, x)]
            seen[y][x] = True
            pts = []
            while stack:
                a, b = stack.pop()
                pts.append((a, b))
                for dy, dx in nb:
                    p, q = a + dy, b + dx
                    if 0 <= p < h and 0 <= q < w and not seen[p][q]:
                        v = g[p][q]
                        if v != bg and (multi or v == c):
                            seen[p][q] = True
                            stack.append((p, q))
            out.append(pts)
    return out


def color_regions(g, diag=False):
    """Components of every colour including background."""
    h, w = shape(g)
    seen = [[False] * w for _ in range(h)]
    out = []
    nb = [(-1, 0), (1, 0), (0, -1), (0, 1)] + ([(-1, -1), (-1, 1), (1, -1), (1, 1)] if diag else [])
    for y in range(h):
        for x in range(w):
            if seen[y][x]:
                continue
            c = g[y][x]
            stack = [(y, x)]
            seen[y][x] = True
            pts = []
            while stack:
                a, b = stack.pop()
                pts.append((a, b))
                for dy, dx in nb:
                    p, q = a + dy, b + dx
                    if 0 <= p < h and 0 <= q < w and not seen[p][q] and g[p][q] == c:
                        seen[p][q] = True
                        stack.append((p, q))
            out.append((c, pts))
    return out


class Obj:
    __slots__ = ("pts", "g", "bg", "y0", "x0", "y1", "x1", "_crop", "_mask", "colors", "size")

    def __init__(self, g, pts, bg):
        self.pts = pts
        self.g = g
        self.bg = bg
        self.y0, self.x0, self.y1, self.x1 = bbox(pts)
        self._crop = None
        self._mask = None
        self.colors = Counter(g[y][x] for y, x in pts)
        self.size = len(pts)

    @property
    def h(self):
        return self.y1 - self.y0

    @property
    def w(self):
        return self.x1 - self.x0

    def crop(self):
        if self._crop is None:
            self._crop = crop(self.g, self.y0, self.x0, self.y1, self.x1)
        return self._crop

    def mask(self):
        """Object cells only, other cells bg."""
        if self._mask is None:
            m = [[self.bg] * self.w for _ in range(self.h)]
            for y, x in self.pts:
                m[y - self.y0][x - self.x0] = self.g[y][x]
            self._mask = G(m)
        return self._mask

    def solid(self):
        """Crop with every non-bg cell painted in the object's main colour."""
        c = self.color
        return tuple(tuple(c if v != self.bg else v for v in r) for r in self.crop())

    def color1(self):
        return ((self.color,),)

    def shape_key(self):
        return frozenset((y - self.y0, x - self.x0) for y, x in self.pts)

    @property
    def color(self):
        return self.colors.most_common(1)[0][0]


_OBJ_CACHE = {}


def objects(g, bg=None, diag=False, multi=False):
    if bg is None:
        bg = bg_of(g)
    k = (g, bg, diag, multi)
    r = _OBJ_CACHE.get(k)
    if r is None:
        if len(_OBJ_CACHE) > 3000:
            _OBJ_CACHE.clear()
        r = _OBJ_CACHE[k] = [Obj(g, pts, bg) for pts in components(g, bg, diag, multi)]
    return r


_SPL = {}


def split_lines(g):
    r = _SPL.get(g, 0)
    if r == 0:
        if len(_SPL) > 5000:
            _SPL.clear()
        r = _SPL[g] = _split_lines(g)
    return r


def _split_lines(g):
    """Find full rows/cols of a single colour that act as separators. Returns (color, rows, cols) or None."""
    h, w = shape(g)
    best = None
    for c in set(cells(g)):
        rows = [y for y in range(h) if all(v == c for v in g[y])]
        cols = [x for x in range(w) if all(g[y][x] == c for y in range(h))]
        if not rows and not cols:
            continue
        if len(rows) == h or len(cols) == w:
            continue
        score = len(rows) + len(cols) + (100 if c != bg_of(g) else 0)
        if best is None or score > best[0]:
            best = (score, c, rows, cols)
    if best is None:
        return None
    return best[1], best[2], best[3]


def segments(n, lines):
    out = []
    s = 0
    for l in sorted(lines) + [n]:
        if l > s:
            out.append((s, l))
        s = l + 1
    return out


_PAN = {}


def panels(g):
    r = _PAN.get(g, 0)
    if r == 0:
        if len(_PAN) > 5000:
            _PAN.clear()
        r = _PAN[g] = _panels(g)
    return r


def _panels(g):
    """Split by separator lines into a 2D list of sub-grids (row-major). None if no separators."""
    sp = split_lines(g)
    if not sp:
        return None
    c, rows, cols = sp
    h, w = shape(g)
    rs, cs = segments(h, rows), segments(w, cols)
    if len(rs) * len(cs) < 2:
        return None
    return c, [[crop(g, a, b, c2, d) for (b, d) in cs] for (a, c2) in rs]
