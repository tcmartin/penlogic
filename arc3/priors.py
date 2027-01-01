"""General priors that do not depend on a particular game's layout.

RegionMatch: "make region A look like region B". Built and tested on synthetic frames only
(test_priors.py), without looking at any game, so it counts as unseen on every development
game in the cross-validation.

Evidence that a region is editable comes from play: a click inside it changed pixels inside it
and nowhere far away. A reference is any other object whose bounding box has the same shape at
an integer scale (1-4x, either way), under any of the eight rotations and flips. Colours may
differ between the two, so a one-to-one colour map is fitted from where they already agree. The
pair with the fewest mismatched cells (and at most half of them wrong) is the goal; the agent
clicks the mismatched cells of A, checks that each click changed the cell, and when nothing is
left to fix presses each untried key once, in case the game needs a submit.
"""

from collections import Counter

import numpy as np
from scipy.ndimage import label, find_objects

EIGHT = np.ones((3, 3), int)


def dihedral(g):
    out = []
    for k in range(4):
        r = np.rot90(g, k)
        out.append((("rot", k), r))
        out.append((("flip", k), np.fliplr(r)))
    return out


def downscale(g, k):
    """Block mode of a k x k tiling (g's shape must be divisible by k)."""
    h, w = g.shape[0] // k, g.shape[1] // k
    out = np.zeros((h, w), g.dtype)
    for i in range(h):
        for j in range(w):
            blk = g[i * k:(i + 1) * k, j * k:(j + 1) * k].ravel()
            out[i, j] = Counter(blk.tolist()).most_common(1)[0][0]
    return out


def gridded(g, k, gap):
    """Cells of size k at pitch k + gap, if every cell is uniform: (cell grid, pitch) or None."""
    h, w = g.shape
    P = k + gap
    if (h + gap) % P or (w + gap) % P:
        return None
    ny, nx = (h + gap) // P, (w + gap) // P
    out = np.zeros((ny, nx), g.dtype)
    for i in range(ny):
        for j in range(nx):
            blk = g[i * P:i * P + k, j * P:j * P + k]
            if (blk != blk[0, 0]).any():
                return None
            out[i, j] = blk[0, 0]
    return out, P


def cells(g, k=None):
    """The picture's cells: the largest cell size (up to 8), with gaps of up to 3 pixels between
    cells allowed. With k given (learned from a click), only that size is tried.
    Returns (cell grid, cell size, pitch)."""
    for kk in ([k] if k else range(8, 1, -1)):
        for gap in range(0, 4):
            r = gridded(g, kk, gap)
            if r is not None and r[0].size >= 1:
                return r[0], kk, r[1]
    return g, 1, 1


def colour_map(a, b):
    """One-to-one map from b's colours to a's colours, greedy by co-occurrence."""
    co = Counter(zip(b.ravel().tolist(), a.ravel().tolist()))
    used_a, m = set(), {}
    for (cb, ca), n in co.most_common():
        if cb in m or ca in used_a:
            continue
        m[cb] = ca
        used_a.add(ca)
    return m


def objects(f, vol, min_side=3, max_area=0.4):
    """Bounding boxes (y0, y1, x0, x1) of 8-connected non-floor objects, and of groups of
    objects less than three pixels apart (a grid of separate tiles is one group)."""
    from scipy.ndimage import binary_dilation
    floor = Counter(f.ravel().tolist()).most_common(1)[0][0]
    m = (f != floor) & ~vol
    out = []
    for grow in (0, 1):
        g = binary_dilation(m, iterations=grow) if grow else m
        lab, n = label(g, structure=EIGHT)
        for sl in find_objects(lab):
            if sl is None:
                continue
            ys, xs = np.nonzero(m[sl])
            if len(ys) == 0:
                continue
            sl = (slice(sl[0].start + ys.min(), sl[0].start + ys.max() + 1),
                  slice(sl[1].start + xs.min(), sl[1].start + xs.max() + 1))
            box = _box(sl, f, vol, min_side, max_area)
            if box is not None and box not in out:
                out.append(box)
    return out


def _box(sl, f, vol, min_side, max_area):
    h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
    if min(h, w) < min_side or h * w > max_area * f.size or vol[sl].any():
        return None
    return (sl[0].start, sl[0].stop - 1, sl[1].start, sl[1].stop - 1)


def contains(box, y, x, pad=0):
    return box[0] - pad <= y <= box[1] + pad and box[2] - pad <= x <= box[3] + pad


class RegionMatch:
    def __init__(self, max_mismatch=0.5):
        self.max_mismatch = max_mismatch
        self.new_level()

    def new_level(self):
        self.off = False
        self.pending = None
        self.fixed = set()  # (box, cell) clicks that did nothing
        self.clicks = 0
        self.budget = None
        self.keys_done = set()
        self.best_seen = None
        self.no_gain = 0
        self.edit_boxes = []  # boxes where a click changed only that box
        self.goal = None
        self.goals_tried = set()
        self.wait = 0
        self.a_colours = {}  # editable box -> colours seen in it
        self.a_cell = {}  # editable box -> cell size seen in click responses

    # ---- evidence from play ----
    def observe_click(self, f0, f1, x, y, vol):
        """Record whether a click at (x, y) changed the object it hit, and only that object."""
        diff = (f0 != f1) & ~vol
        if self.pending is not None:
            box, cell, k = self.pending
            self.pending = None
            cy, cx = cell
            if not diff[box[0]:box[1] + 1, box[2]:box[3] + 1].any():
                self.fixed.add((box, cell))
        if not diff.any():
            return
        for box in objects(f0, vol):
            if contains(box, y, x):
                inside = diff[box[0]:box[1] + 1, box[2]:box[3] + 1].sum()
                if inside >= 0.8 * diff.sum() and box not in self.edit_boxes:
                    self.edit_boxes.append(box)
                if inside >= 0.8 * diff.sum():
                    ys, xs = np.nonzero(diff)
                    h, w = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
                    if h == w:
                        self.a_cell[box] = min(self.a_cell.get(box, 99), int(h))
                    sl = (slice(box[0], box[1] + 1), slice(box[2], box[3] + 1))
                    self.a_colours.setdefault(box, set()).update(f0[sl].ravel().tolist() + f1[sl].ravel().tolist())

    # ---- goal ----
    def pairs(self, f, vol):
        objs = objects(f, vol)
        edit = self.edit_boxes
        out = []
        apart = lambda a, b: a[1] < b[0] or b[1] < a[0] or a[3] < b[2] or b[3] < a[2]
        for A in edit:
            ga = f[A[0]:A[1] + 1, A[2]:A[3] + 1]
            for B in objs:
                if not apart(A, B) or any(not apart(B, e) for e in edit):
                    continue
                gb = f[B[0]:B[1] + 1, B[2]:B[3] + 1]
                for t, tb in dihedral(gb):
                    best = self.compare(ga, tb, ka=self.a_cell.get(A))
                    if best is None:
                        continue
                    frac, wrong, k, big_a, cells, _ = best
                    # Plain copies are the most common case; turned ones must fit clearly better.
                    pen = 0.0 if t == ("rot", 0) else 0.08
                    out.append((frac + pen - 0.002 * cells, len(wrong), A, B, t, wrong, k, big_a))
        out.sort(key=lambda r: (r[0], r[1]))
        return out

    def compare(self, ga, gb, strict=True, mode="fit", cmap=None, ka=None):
        """Mismatched cells of A against B at a common scale: (fraction, cells, k, a_is_bigger)."""
        # Cell size learned from clicks (a click changes one cell) when known.
        r = cells(ga, ka) if ka else None
        if r is None or r[1] == 1:
            r = cells(ga)
        ga, ca, pa = r
        gb, _, _ = cells(gb)
        (ha, wa), (hb, wb) = ga.shape, gb.shape
        if (ha, wa) == (hb, wb):
            a, b, k, big_a = ga, gb, 1, True
        elif ha % hb == 0 and wa % wb == 0 and ha // hb == wa // wb and ha // hb <= 4:
            k = ha // hb
            a, b, big_a = downscale(ga, k), gb, True
        elif hb % ha == 0 and wb % wa == 0 and hb // ha == wb // wa and hb // ha <= 4:
            k = hb // ha
            a, b, big_a = ga, downscale(gb, k), False
        else:
            return None
        if a.size < 4 or len(set(b.ravel().tolist())) < 2:
            return None
        m = colour_map(a, b)
        if mode == "same":
            m = {c: c for c in set(b.ravel().tolist())}
        elif mode == "swap":
            top = [c for c, _ in Counter(b.ravel().tolist()).most_common(2)]
            if len(top) == 2:
                m[top[0]], m[top[1]] = m.get(top[1], -1), m.get(top[0], -1)
        if cmap is not None:
            m = cmap
        lut = np.full(256, -1, int)
        for c, v in m.items():
            lut[c] = v
        want = lut[b]
        # A reference colour with no counterpart yet wants any colour not already taken.
        taken = np.isin(a, [v for v in m.values() if v >= 0])
        wrong = np.argwhere((want != a) & ~((want == -1) & ~taken))
        frac = len(wrong) / a.size
        if strict and (frac > self.max_mismatch or len(wrong) == a.size):
            return None
        # Cell size of A in pixels, for clicking.
        # Pixel pitch and centre offset of A's cells, for clicking.
        return frac, [tuple(int(v) for v in w) for w in wrong], (pa * (k if big_a else 1), ca // 2 if not big_a or k == 1 else pa * k // 2), True, a.size, m

    def plan(self, f, vol, legal):
        """Next action towards the committed (A, B, turn) goal, or None. A goal is chosen once
        (plain copies preferred) and kept; when it is complete and the keys have been tried, or
        it stops improving, the next best goal is tried."""
        if self.off or 6 not in legal or not self.edit_boxes:
            return None
        if self.goal is None and self.wait > 0:
            self.wait -= 1
            return None
        for _ in range(3):
            if self.goal is None:
                goals = []
                for p in self.pairs(f, vol)[:12]:
                    A, B, t = p[2], p[3], p[4]
                    gb = dict(dihedral(f[B[0]:B[1] + 1, B[2]:B[3] + 1]))[t]
                    bcols = set(gb.ravel().tolist())
                    modes = (["same"] if bcols <= self.a_colours.get(A, set()) else []) + ["fit", "swap"]
                    for m in modes:
                        if (A, B, t, m) in self.goals_tried:
                            continue
                        r = self.compare(f[A[0]:A[1] + 1, A[2]:A[3] + 1], gb, strict=False, mode=m, ka=self.a_cell.get(A))
                        if r is None or not r[1]:
                            continue
                        # Prior order: plain copy before turned copies, same colours before fitted
                        # ones; the mismatch only breaks ties within a group.
                        pen = (0.0 if t == ("rot", 0) else 4.0) + {"same": 0.0, "fit": 1.0, "swap": 2.0}[m]
                        goals.append((r[0] + pen - 0.002 * r[4], A, B, t, m, len(r[1]), r[5]))
                goals.sort(key=lambda g: g[0])
                goals = [g[1:] for g in goals]
                if len(self.goals_tried) >= 8:
                    self.off = True
                    return None
                if not goals:
                    self.wait = 5  # nothing to match yet; look again in a few steps
                    return None
                A, B, t, mode, n, cmap = goals[0]
                self.goal = (A, B, t, mode)
                self.goals_tried.add(self.goal)
                self.cmap = cmap
                self.budget, self.clicks, self.best_seen, self.no_gain = 3 * n + 8, 0, None, 0
                self.keys_done = set()
            A, B, t, mode = self.goal
            gb = dict(dihedral(f[B[0]:B[1] + 1, B[2]:B[3] + 1]))[t]
            self.a_colours.setdefault(A, set()).update(f[A[0]:A[1] + 1, A[2]:A[3] + 1].ravel().tolist())
            r = self.compare(f[A[0]:A[1] + 1, A[2]:A[3] + 1], gb, strict=False, mode=mode, cmap=self.cmap,
                             ka=self.a_cell.get(A))
            if r is None:
                self.goal = None
                continue
            frac, wrong, k, big_a, _, _ = r
            n = len(wrong)
            if self.best_seen is None or n < self.best_seen:
                self.best_seen, self.no_gain = n, 0
            else:
                self.no_gain += 1
            todo = [c for c in wrong if (A, c) not in self.fixed]
            if self.no_gain > 2 * max(n, 4) or self.clicks >= self.budget or (wrong and not todo):
                self.goal = None
                continue
            if not todo:
                for key in sorted(legal):
                    if key not in (0, 6) and key not in self.keys_done:
                        self.keys_done.add(key)
                        return (key,)
                self.goal = None
                continue
            cy, cx = todo[0]
            pitch, off = k
            y, x = A[0] + cy * pitch + off, A[2] + cx * pitch + off
            self.pending = (A, (cy, cx), k)
            self.clicks += 1
            return (6, int(x), int(y))
        return None


class EffectModel:
    """Online fit of what happens when the avatar steps into each colour (in-context learning
    inside one game). Every keyboard step is a data point: (colour ahead, outcome), with
    outcomes pass, blocked, vanish (a pick-up), stay, push, die, clear. The posterior is a
    Dirichlet count table; predictions drive walk-target values, and colours whose effect is
    still uncertain get an exploration bonus (test what you cannot predict yet)."""

    OUT = ("pass", "blocked", "vanish", "stay", "push", "die", "clear")
    VALUE = {"pass": 0.0, "blocked": -0.6, "vanish": 0.8, "stay": 0.0, "push": 0.3, "die": -3.0, "clear": 3.0}

    def __init__(self, prior=0.3):
        self.prior = prior
        self.n = {}

    def observe(self, colour, outcome):
        if colour is None:
            return
        c = self.n.setdefault(int(colour), Counter())
        if sum(c.values()) >= 3 and self.prob(colour, outcome) < 0.1:
            # A confident prediction failed (a new level changed what this colour does):
            # start this colour's evidence again.
            c.clear()
        c[outcome] += 1

    def count(self, colour):
        return sum(self.n.get(int(colour), Counter()).values())

    def prob(self, colour, outcome):
        c = self.n.get(int(colour), Counter())
        tot = sum(c.values()) + self.prior * len(self.OUT)
        return (c[outcome] + self.prior) / tot

    def value(self, colour, explore=0.6):
        """Expected value of stepping into this colour, plus a bonus that shrinks with evidence."""
        v = sum(self.prob(colour, o) * w for o, w in self.VALUE.items())
        return v + explore / (1.0 + self.count(colour))


def solve_mod(A, b, p):
    """Solve A x = b (mod p), p prime, by Gaussian elimination. Returns x or None.
    Free variables are set to 0 (fewest clicks is not guaranteed, but any solution clears)."""
    A = [list(r) for r in A]
    b = list(b)
    n, m = len(A), len(A[0]) if A else 0
    piv_cols, r = [], 0
    for c in range(m):
        pr = next((i for i in range(r, n) if A[i][c] % p), None)
        if pr is None:
            continue
        A[r], A[pr] = A[pr], A[r]
        b[r], b[pr] = b[pr], b[r]
        inv = pow(A[r][c] % p, p - 2, p)
        A[r] = [(v * inv) % p for v in A[r]]
        b[r] = (b[r] * inv) % p
        for i in range(n):
            if i != r and A[i][c] % p:
                k = A[i][c]
                A[i] = [(vi - k * vr) % p for vi, vr in zip(A[i], A[r])]
                b[i] = (b[i] - k * b[r]) % p
        piv_cols.append(c)
        r += 1
        if r == n:
            break
    if any(b[i] % p for i in range(r, n)):
        return None
    x = [0] * m
    for i, c in enumerate(piv_cols):
        x[c] = b[i] % p
    return x


class ClickModel:
    """Online model of what a click does, fitted inside the game (in-context learning for clicks).

    The board is a lattice of single-colour tiles. After every click it records which tiles
    changed, as offsets from the clicked tile, and how each colour changed. Tiles share one
    stencil (cell, cross, row, column, ...); other clickable objects (buttons, actuators) each get
    their own observed effect. Colours advance around a learned cycle, so clicking is addition
    modulo the cycle length, and a goal (the board matching a reference picture, or all tiles one
    colour) is reached by solving a linear system. Objects whose effect has not been observed
    get an exploration click first.
    """

    def __init__(self):
        self.stencil = Counter()  # offset -> times changed
        self.chances = Counter()  # offset -> clicks where that offset was on the board
        self.clicks = 0  # tile clicks observed
        self.cycle_next = {}  # colour -> next colour
        self.verified = 0  # tile clicks in a row whose effect the model predicted
        self.actuators = {}  # object key -> Counter(tile -> steps)
        self.kind_eff = {}  # appearance of a special tile -> Counter(offset) (tile-dependent stencils)
        self.kind_n = Counter()
        self.kind_chance = {}
        self.new_level()

    def new_level(self):
        self.geom = None  # (s, p, rows, cols, y0, x0, present tiles)
        self.plan_q = []
        self.goals_tried = []
        self.goal = None
        self.off = False
        self.fails = 0
        self.probe_keys = set()
        self.pending = None
        self.acts_seen = set()
        self.probes = 0
        self.obj_probes = 0
        self.clicked_objs = set()
        self.actuators = {}
        self.special = {}  # lattice position -> appearance, for tiles drawn with a mark
        self.special_probes = 0

    # ---- board reading ----
    def read(self, f, vol):
        from patterns import lattice
        if self.geom is None:
            lat = lattice(f, vol)
            if lat is None:
                return None
            s, p, tiles = lat
            ys = sorted({y for y, x in tiles})
            xs = sorted({x for y, x in tiles})
            y0, x0 = ys[0], xs[0]
            cells = {((y - y0) // p, (x - x0) // p) for y, x in tiles if (y - y0) % p == 0 and (x - x0) % p == 0}
            if len(cells) < 4:
                return None
            rows = max(r for r, c in cells) + 1
            cols = max(c for r, c in cells) + 1
            self.geom = (s, p, rows, cols, y0, x0, sorted(cells))
            # Tiles at lattice positions drawn with a mark: they may have their own stencil.
            bg = Counter(f.ravel().tolist()).most_common(1)[0][0]
            for r in range(rows):
                for c in range(cols):
                    if (r, c) in cells:
                        continue
                    crop = f[y0 + r * p:y0 + r * p + s, x0 + c * p:x0 + c * p + s]
                    if crop.shape != (s, s) or vol[y0 + r * p:y0 + r * p + s, x0 + c * p:x0 + c * p + s].any():
                        continue
                    maj = Counter(crop.ravel().tolist()).most_common(1)[0][0]
                    if maj == bg or (crop == maj).all():
                        continue
                    self.special[(r, c)] = np.packbits(crop != maj).tobytes()
        s, p, rows, cols, y0, x0, cells = self.geom
        out = {(r, c): int(f[y0 + r * p + s // 2, x0 + c * p + s // 2]) for r, c in cells}
        for (r, c) in self.special:
            crop = f[y0 + r * p:y0 + r * p + s, x0 + c * p:x0 + c * p + s]
            out[(r, c)] = Counter(crop.ravel().tolist()).most_common(1)[0][0]
        return out

    def tile_at(self, x, y):
        if self.geom is None:
            return None
        s, p, rows, cols, y0, x0, cells = self.geom
        r, c = (y - y0) // p, (x - x0) // p
        if y < y0 or x < x0 or (y - y0) % p >= s or (x - x0) % p >= s or ((r, c) not in set(cells) and (r, c) not in self.special):
            return None
        return (r, c)

    def centre(self, t):
        s, p, rows, cols, y0, x0, cells = self.geom
        return (x0 + t[1] * p + s // 2, y0 + t[0] * p + s // 2)

    # ---- fitting ----
    def observe(self, f0, f1, x, y, vol):
        b0 = self.read(f0, vol)
        if b0 is None:
            return
        b1 = self.read(f1, vol)
        changed = {t: (b0[t], b1[t]) for t in b0 if b1.get(t) is not None and b0[t] != b1[t]}
        for c0, c1 in changed.values():
            self.cycle_next.setdefault(c0, Counter())[c1] += 1
        before = (self.stencil_set(), len(self.kind_eff))
        t = self.tile_at(x, y)
        if t is not None and t in self.special:
            app = self.special[t]
            self.kind_n[app] += 1
            eff = self.kind_eff.setdefault(app, Counter())
            ch = self.kind_chance.setdefault(app, Counter())
            for u in b0:
                ch[(u[0] - t[0], u[1] - t[1])] += 1
            for u in changed:
                eff[(u[0] - t[0], u[1] - t[1])] += 1
            t = None
            special_click = True
        else:
            special_click = False
        if t is not None:
            st = self.stencil_set()
            if st:
                # Check the current model before updating it: confirmed predictions license
                # multi-click plans.
                pred = {(t[0] + d[0], t[1] + d[1]) for d in st if (t[0] + d[0], t[1] + d[1]) in b0}
                self.verified = self.verified + 1 if pred == set(changed) else 0
            self.clicks += 1
            for u in b0:
                self.chances[(u[0] - t[0], u[1] - t[1])] += 1
            for u in changed:
                self.stencil[(u[0] - t[0], u[1] - t[1])] += 1
        else:
            self.clicked_objs.add(self.obj_key(f0, x, y, vol))
        if t is None and changed and not special_click:
            key = self.obj_key(f0, x, y, vol)
            eff = Counter()
            for u in changed:
                eff[u] += 1
            self.actuators[key] = (eff, (x, y))
        if (self.stencil_set(), len(self.kind_eff)) != before:
            # New evidence about what clicks do: goals that failed may be reachable now.
            self.off = False
            self.goals_tried = []
        if self.pending is not None:
            exp, self.pending = self.pending, None
            if set(changed) != exp:
                self.fails += 1
                self.plan_q = []  # the model was wrong: refit and plan again
                if self.goals_tried:
                    self.goals_tried.pop()  # the goal was not disproved, the model was

    @staticmethod
    def obj_key(f, x, y, vol):
        """The clicked object, by the bounding box of its single-colour region."""
        from scipy.ndimage import label
        lab, _ = label(f == f[y, x])
        ys, xs = np.nonzero(lab == lab[y, x])
        return (int(ys.min()), int(xs.min()), int(ys.max()), int(xs.max()))

    def untested_objects(self, f, vol):
        """Small objects off the board that have never been clicked: their effect is unknown."""
        from agent import components
        s, p, rows, cols, y0, x0, tl = self.geom
        by1, bx1 = y0 + (rows - 1) * p + s - 1, x0 + (cols - 1) * p + s - 1
        out = []
        for c in components(f, vol):
            if c["area"] > 64 or c["area"] < 2:
                continue
            if not (c["y1"] < y0 - 1 or c["y0"] > by1 + 1 or c["x1"] < x0 - 1 or c["x0"] > bx1 + 1):
                continue
            k = (c["y0"], c["x0"], c["y1"], c["x1"])
            if k not in self.clicked_objs:
                out.append((c["x"], c["y"], k))
        return out

    def cycle(self):
        """Colours in click order, if the observed transitions form one cycle."""
        nxt = {c: n.most_common(1)[0][0] for c, n in self.cycle_next.items()}
        if not nxt:
            return None
        start = next(iter(nxt))
        order, c = [start], nxt[start]
        while c != start and c in nxt and len(order) < 10:
            order.append(c)
            c = nxt[c]
        if c != start:
            # A chain that has not closed yet: assume it wraps (two-colour toggles close at once).
            if c not in order:
                order.append(c)
        return order

    def stencil_set(self):
        if self.clicks == 0:
            return None
        return {d for d, n in self.stencil.items() if n >= 0.5 * self.chances[d]}

    def unknown_near(self):
        """Offsets next to the clicked tile whose effect has never been observable."""
        return [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if self.chances[(dy, dx)] == 0]

    def probe_tile(self, board):
        """An interior tile (all eight neighbours on the board): its click shows the whole
        local stencil. The click whose effect is most uncertain."""
        inner = [t for t in sorted(board) if all((t[0] + dy, t[1] + dx) in board for dy in (-1, 0, 1) for dx in (-1, 0, 1))]
        return inner[len(inner) // 2] if inner else None

    # ---- planning ----
    def goals(self, f, vol, board, order):
        """Target boards: a reference picture of the board's shape drawn elsewhere, then
        'all tiles one colour' for each colour of the cycle."""
        from priors import objects, cells as cellgrid
        s, p, rows, cols, y0, x0, tl = self.geom
        out = []
        by0, by1 = y0, y0 + (rows - 1) * p + s - 1
        bx0, bx1 = x0, x0 + (cols - 1) * p + s - 1
        for B in objects(f, vol):
            if not (B[1] < by0 or B[0] > by1 or B[3] < bx0 or B[2] > bx1):
                continue
            g, k, _ = cellgrid(f[B[0]:B[1] + 1, B[2]:B[3] + 1])
            if g.shape == (rows, cols) and set(g.ravel().tolist()) <= set(order):
                out.append(("ref", {(r, c): int(g[r, c]) for r, c in board}))
        for col in sorted(order, key=lambda c: -sum(v == c for v in board.values())):
            out.append(("uniform", {t: col for t in board}))
        return out

    def plan(self, f, vol, legal):
        if self.off or 6 not in legal:
            return None
        board = self.read(f, vol)
        if board is None:
            return None
        if self.plan_q:
            t, exp = self.plan_q.pop(0)
            self.pending = exp
            x, y = self.centre(t) if isinstance(t, tuple) and len(t) == 2 and t in board else t
            return (6, int(x), int(y))
        st = self.stencil_set()
        order = self.cycle()
        untested = [t for t, app in sorted(self.special.items()) if app not in self.kind_eff]
        if untested and (st or self.kind_eff) and self.special_probes < 6:
            # A marked tile of a new kind: its effect is unknown, so click it once.
            t = untested[0]
            self.special_probes += 1
            return (6,) + tuple(int(v) for v in self.centre(t))
        if st and self.unknown_near() and self.probes < 2:
            t = self.probe_tile(board)
            if t is not None:
                self.probes += 1
                return (6,) + tuple(int(v) for v in self.centre(t))
        if (st is None or not st) and self.actuators and self.obj_probes < 16:
            # The board itself does not respond (or nothing is known): buttons elsewhere may
            # drive it. Click the untested ones to learn what they do.
            cand = self.untested_objects(f, vol)
            if cand:
                x, y, k = cand[0]
                self.obj_probes += 1
                self.clicked_objs.add(k)
                return (6, int(x), int(y))
        plain = [t for t in sorted(board) if t not in self.special]
        if st is None and plain and (self.actuators or self.kind_eff) and self.probes < 2:
            # Plain tiles have never been clicked: their effect is unknown, so test one.
            t = self.probe_tile({t: 0 for t in plain}) or plain[len(plain) // 2]
            self.probes += 1
            return (6,) + tuple(int(v) for v in self.centre(t))
        if st is None and (self.actuators or self.kind_eff):
            st = set()
        if st and self.verified < 1:
            return None  # the stencil has not predicted a click correctly yet
        if st is None or order is None or len(order) < 2 or self.fails > 6:
            return None  # nothing observed yet: the explorer's clicks are the first data
        k = len(order)
        if k not in (2, 3, 5, 7):
            return None
        idx = {c: i for i, c in enumerate(order)}
        if any(v not in idx for v in board.values()):
            return None
        tiles = sorted(board)
        cols_ = []
        for t in tiles:
            if t in self.special:
                app = self.special[t]
                if app not in self.kind_eff:
                    continue
                ch = self.kind_chance.get(app, Counter())
                offs = {d for d, k in self.kind_eff[app].items() if k >= 0.5 * ch[d]}
            else:
                offs = st
            cols_.append((t, {(t[0] + d[0], t[1] + d[1]) for d in offs if (t[0] + d[0], t[1] + d[1]) in board}))
        for key, (eff, xy) in self.actuators.items():
            cols_.append((xy, set(eff)))
        if not st:
            cols_ = [c for c in cols_ if not (c[0] in board and c[0] not in self.special)]  # plain tiles do nothing
        for name, target in self.goals(f, vol, board, order):
            gk = (name, tuple(sorted(target.items())))
            if gk in self.goals_tried:
                continue
            if all(board[t] == target[t] for t in tiles):
                continue
            A = [[1 if u in eff else 0 for _, eff in cols_] for u in tiles]
            b = [(idx[target[u]] - idx[board[u]]) % k for u in tiles]
            x = solve_mod(A, b, k)
            self.goals_tried.append(gk)
            if x is None:
                continue
            q = []
            for (t, eff), n in zip(cols_, x):
                q += [(t, eff)] * n
            if not q or len(q) > 60:
                continue
            self.plan_q = q
            t, exp = self.plan_q.pop(0)
            self.pending = exp
            xx, yy = self.centre(t) if t in board else t
            return (6, int(xx), int(yy))
        self.off = True
        return None
