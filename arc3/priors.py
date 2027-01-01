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
        self.n.setdefault(int(colour), Counter())[outcome] += 1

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
