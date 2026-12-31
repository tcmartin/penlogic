"""Reference patterns: goals of the form "make these editable tiles look like that picture".

MiniMap covers one common kind of reference. The play area is a lattice of single-colour tiles,
and some lattice positions hold a tile with a small 3x3 picture instead. The picture describes
the tile's 3x3 neighbourhood: picture cells of one colour mean "same colour as my centre", cells
of the other colour mean "a different tile colour". Which picture colour means "same" is taken
from tiles whose neighbourhoods already agree with their picture (worked examples), remembered
for later levels, and otherwise tried one way and then the other.

The agent edits tiles by clicking them and checks after each click that the tile changed. Tiles
that do not respond are left alone.
"""

from collections import Counter

import numpy as np



def blocks3(win):
    """The 3x3 picture in a square window made of uniform blocks, or None."""
    s = win.shape[0]
    if s % 3 or s < 3:
        return None
    b = s // 3
    out = np.zeros((3, 3), int)
    for i in range(3):
        for j in range(3):
            blk = win[i * b:(i + 1) * b, j * b:(j + 1) * b]
            if (blk != blk[0, 0]).any():
                return None
            out[i, j] = blk[0, 0]
    return out


def lattice(f, vol):
    """Square single-colour tiles that repeat at a fixed pitch: (size, pitch, {(y, x): colour})."""
    from agent import components
    comps = components(f, vol)
    sq = [c for c in comps if c["y1"] - c["y0"] == c["x1"] - c["x0"] >= 2
          and c["area"] == (c["y1"] - c["y0"] + 1) ** 2]
    if len(sq) < 4:
        return None
    s = Counter(c["y1"] - c["y0"] + 1 for c in sq).most_common(1)[0][0]
    tiles = {(c["y0"], c["x0"]): c["color"] for c in sq if c["y1"] - c["y0"] + 1 == s}
    if len(tiles) < 4:
        return None
    gaps = Counter()
    for (y, x) in tiles:
        dx = [x2 - x for (y2, x2) in tiles if y2 == y and x2 > x]
        dy = [y2 - y for (y2, x2) in tiles if x2 == x and y2 > y]
        if dx:
            gaps[min(dx)] += 1
        if dy:
            gaps[min(dy)] += 1
    if not gaps:
        return None
    p = gaps.most_common(1)[0][0]
    if p < s or p > 3 * s:
        return None
    return s, p, tiles


class MiniMap:
    def __init__(self):
        self.same_votes = Counter()  # picture colour -> times it meant "same as centre"
        self.seen_examples = set()
        self.new_level()

    def new_level(self):
        self.fixed = set()  # tiles that did not respond to a click
        self.tried = []  # hypotheses tried this level
        self.h = None
        self.pending = None
        self.fails = 0
        self.clicks = 0
        self.hits = Counter()
        self.off = False
        self.level_id = getattr(self, "level_id", 0) + 1

    def analyse(self, f, vol):
        lat = lattice(f, vol)
        if lat is None:
            return None
        s, p, tiles = lat
        colours = Counter(tiles.values())
        minis = []
        cand = set()
        for (ty, tx) in tiles:
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    cand.add((ty + dy * p, tx + dx * p))
        for (y, x) in sorted(cand):
            if (y, x) in tiles or y < 0 or x < 0 or y + s > 64 or x + s > 64 or vol[y:y + s, x:x + s].any():
                continue
            pic = blocks3(f[y:y + s, x:x + s])
            if pic is None or len(set(pic.ravel().tolist())) < 2:
                continue
            if (pic == pic[1, 1]).sum() != 1:
                continue  # the centre colour marks the tile itself
            minis.append(((y, x), pic))
        if not minis:
            return None
        return s, p, tiles, colours, minis

    def wanted(self, pic, same):
        """Constraint for each neighbour offset under hypothesis `same`: (True, c) means the
        tile must have colour c, (False, c) means it must not."""
        centre = int(pic[1, 1])
        out = {}
        for i in range(3):
            for j in range(3):
                if (i, j) != (1, 1):
                    out[(i - 1, j - 1)] = (int(pic[i, j]) == same, centre)
        return out

    @staticmethod
    def ok(colour, cons):
        return all((colour == c) == eq for eq, c in cons)

    def hypotheses(self, minis):
        cols = Counter()
        for _, pic in minis:
            for v in pic.ravel().tolist():
                if v != int(pic[1, 1]):
                    cols[v] += 1
        return sorted(cols)

    def plan(self, f, vol):
        """Next tile to click, as (x, y), or None."""
        if self.off:
            return None
        a = self.analyse(f, vol)
        if a is None:
            return None
        s, p, tiles, colours, minis = a
        hyps = self.hypotheses(minis)
        if not hyps:
            return None
        # Worked examples: pictures whose neighbourhood already agrees under one hypothesis.
        for pos, pic in minis:
            ok = []
            for h in hyps:
                want = self.wanted(pic, h)
                nb = [(pos[0] + dy * p, pos[1] + dx * p) for dy, dx in want]
                if sum(q in tiles for q in nb) < 6:
                    continue
                if all(self.ok(tiles.get((pos[0] + dy * p, pos[1] + dx * p)), [c]) for (dy, dx), c in want.items()
                       if (pos[0] + dy * p, pos[1] + dx * p) in tiles):
                    ok.append(h)
            if len(ok) == 1 and (self.level_id, pos) not in self.seen_examples:
                self.seen_examples.add((self.level_id, pos))
                self.same_votes[ok[0]] += 1
        if self.h is None:
            order = sorted(hyps, key=lambda h: (-self.same_votes[h], h))
            order = [h for h in order if h not in self.tried]
            if not order:
                self.off = True
                return None
            self.h = order[0]
            self.tried.append(self.h)
        cons = {}
        for pos, pic in minis:
            for (dy, dx), c in self.wanted(pic, self.h).items():
                q = (pos[0] + dy * p, pos[1] + dx * p)
                if q in tiles:
                    cons.setdefault(q, []).append(c)
        bad = [q for q, cs in cons.items() if not self.ok(tiles[q], cs)]
        todo = sorted(q for q in bad if q not in self.fixed and self.hits[q] <= len(colours) + 2)
        if not todo:
            if self.clicks == 0:
                return None  # nothing to do here (worked examples only)
            if bad:
                self.off = True  # the rest does not respond to clicks
                return None
            # Everything agrees but the level did not end: try the other reading next time.
            self.h = None
            if len(self.tried) >= len(hyps):
                self.off = True
            return None
        q = todo[0]
        self.pending = (q, s)
        self.clicks += 1
        self.hits[q] += 1
        return (q[1] + s // 2, q[0] + s // 2)

    def observe(self, f0, f1):
        if self.pending is None:
            return
        (y, x), s = self.pending
        self.pending = None
        if (f0[y:y + s, x:x + s] == f1[y:y + s, x:x + s]).all():
            self.fixed.add((y, x))
            self.fails += 1
            if self.fails > 6:
                self.off = True


def rows_of(objs, key):
    """Group objects into horizontal rows of the same kind (same key), sorted left to right."""
    out = {}
    for o in objs:
        out.setdefault((key(o), o["y0"] // 3), []).append(o)
    return [sorted(v, key=lambda o: o["x0"]) for v in out.values() if len(v) >= 3]


class SlotFill:
    """Fill a row of empty slots with colours, in the order shown by a reference row.

    Layout it looks for: a row of identical small markers (the slots), a row of hollow objects
    with distinct colours (the reference, same count as the slots) and a row of solid objects
    whose colours include every reference colour (the palette). For each slot it clicks the
    palette object of the matching colour, then the slot, and checks that the slot took that
    colour. When every slot is filled it presses each other key once (a submit key).
    """

    def __init__(self):
        self.new_level()

    def new_level(self):
        self.off = False
        self.queue = None
        self.pending = None
        self.keys_done = set()
        self.filled = 0

    @staticmethod
    def order(slots, comps, f):
        """Reading order of the slots. Slots sit inside frames; a frame that reaches into another
        frame's enclosed area (a link box joined to it) is read at that point, depth first."""
        from scipy.ndimage import label, binary_fill_holes
        fallback = sorted(slots, key=lambda o: (o["y0"] // 3, o["x0"]))
        frames = []
        for c in comps:
            if c["area"] >= (c["y1"] - c["y0"] + 1) * (c["x1"] - c["x0"] + 1) or c["area"] < 20:
                continue
            lab, _ = label(f == c["color"])
            m = lab == lab[c["y"], c["x"]]
            hole = binary_fill_holes(m) & ~m
            if not hole.any():
                # Frames with open corners: use the inside of the bounding box.
                hole = np.zeros_like(m)
                hole[c["y0"] + 1:c["y1"], c["x0"] + 1:c["x1"]] = True
                hole &= ~m
            touch = any(m[max(o["y0"] - 1, 0):o["y1"] + 2, max(o["x0"] - 1, 0):o["x1"] + 2].any() for o in slots)
            if not touch and any(hole[o["y"], o["x"]] for o in slots):
                frames.append((c, m, hole))
        if len(frames) <= 1:
            return fallback
        items = {i: [] for i in range(len(frames))}
        for o in slots:
            fs = [i for i, (_, _, h) in enumerate(frames) if h[o["y"], o["x"]]]
            i = min(fs, key=lambda i: frames[i][2].sum())
            items[i].append((o["y0"] // 3, o["x0"], "slot", o))
        child = set()
        for g, (_, mg, _) in enumerate(frames):
            for h, (_, _, hole) in enumerate(frames):
                if h != g and (mg & hole).any():
                    ys, xs = np.nonzero(mg & hole)
                    items[h].append((int(ys.min()) // 3, int(xs.min()), "frame", g))
                    child.add(g)
        out, seen = [], set()

        def walk(i):
            if i in seen:
                return
            seen.add(i)
            for _, _, kind, v in sorted(items[i], key=lambda t: (t[0], t[1])):
                if kind == "slot":
                    out.append(v)
                else:
                    walk(v)
        for i in sorted(range(len(frames)), key=lambda i: (frames[i][0]["y0"], frames[i][0]["x0"])):
            if i not in child:
                walk(i)
        return out if len(out) == len(slots) else fallback

    def analyse(self, f, vol):
        from agent import components
        allc = components(f, vol)
        comps = [c for c in allc if c["area"] < 400]
        solid = lambda c: c["area"] == (c["y1"] - c["y0"] + 1) * (c["x1"] - c["x0"] + 1)
        size = lambda c: (c["y1"] - c["y0"], c["x1"] - c["x0"])
        groups = {}
        for c in comps:
            if c["area"] <= 9 and solid(c):
                groups.setdefault((c["color"], size(c)), []).append(c)
        slotsets = [v for v in groups.values() if len(v) >= 3]
        refs = [r for r in rows_of([c for c in comps if not solid(c) and c["area"] >= 8], size)
                if len(set(o["color"] for o in r)) == len(r)]
        pals = [r for r in rows_of([c for c in comps if solid(c) and c["area"] >= 9], size)
                if len(set(o["color"] for o in r)) == len(r)]
        for sl in slotsets:
            for rf in refs:
                if len(rf) != len(sl):
                    continue
                need = [o["color"] for o in rf]
                for pl in pals:
                    have = {o["color"]: o for o in pl}
                    if sl[0]["color"] in need or not set(need) <= set(have):
                        continue
                    sl = self.order(sl, [c for c in allc if c["area"] >= 20], f)
                    return [(have[c], s, c) for c, s in zip(need, sl)]
        return None

    def plan(self, f, vol, legal):
        if self.off or 6 not in legal:
            return None
        if self.queue is None:
            q = self.analyse(f, vol)
            if q is None:
                self.off = True
                return None
            self.queue = []
            for p, s, c in q:
                self.queue += [("pick", p, c), ("put", s, c)]
        if self.queue:
            kind, o, c = self.queue[0]
            self.pending = (kind, o, c)
            return (6, o["x"], o["y"])
        for k in sorted(legal):
            if k not in (0, 6) and k not in self.keys_done:
                self.keys_done.add(k)
                return (k,)
        self.off = True
        return None

    def observe(self, f0, f1, a):
        if self.pending is None or a[0] != 6:
            return
        kind, o, c = self.pending
        self.pending = None
        box = (slice(max(o["y0"] - 2, 0), o["y1"] + 3), slice(max(o["x0"] - 2, 0), o["x1"] + 3))
        if kind == "pick":
            ok = (f0 != f1).any()
        else:
            ok = bool((f1[box] == c).any() and not (f0[box] == c).any())
        if ok:
            self.queue.pop(0)
        else:
            self.off = True


def shrink(m):
    """A binary picture drawn with square cells, reduced to one pixel per cell."""
    for s in (4, 3, 2):
        h, w = m.shape
        if h % s == 0 and w % s == 0:
            b = m.reshape(h // s, s, w // s, s)
            if (b.all(axis=(1, 3)) == b.any(axis=(1, 3))).all():
                return b.any(axis=(1, 3)), s
    return m, 1


def indicator_pairs(f, vol, floor_colours):
    """Pairs of small pictures in the same ink colour drawn at different scales (a status
    display and the thing it must match, e.g. the key shown in a corner and the lock). Returns
    [(box_a, box_b, matched)] with boxes as (y0, y1, x0, x1)."""
    from scipy.ndimage import label, binary_dilation
    pics = []
    for c in np.unique(f).tolist():
        if c in floor_colours:
            continue
        m = (f == c) & ~vol
        if m.sum() > 400 or m.sum() < 3:
            continue
        lab, n = label(binary_dilation(m, iterations=1))
        for i in range(1, min(n, 12) + 1):
            ys, xs = np.nonzero((lab == i) & m)
            if len(ys) < 3:
                continue
            crop = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            if crop.all() or crop.shape[0] > 16 or crop.shape[1] > 16:
                continue
            pic, s = shrink(crop)
            if pic.shape[0] < 2 or pic.shape[1] < 2 or pic.all():
                continue
            pics.append((c, pic, s, (int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max()))))
    out = []
    for i in range(len(pics)):
        for j in range(i + 1, len(pics)):
            a, b = pics[i], pics[j]
            if a[0] != b[0] or a[2] == b[2]:
                continue
            same_dims = a[1].shape == b[1].shape
            turned = any(np.rot90(a[1], k).shape == b[1].shape and (np.rot90(a[1], k) == b[1]).all()
                         for k in range(4)) or (np.fliplr(a[1]).shape == b[1].shape and (np.fliplr(a[1]) == b[1]).all()) \
                or (np.flipud(a[1]).shape == b[1].shape and (np.flipud(a[1]) == b[1]).all())
            if not (same_dims or turned):
                continue
            matched = same_dims and bool((a[1] == b[1]).all())
            out.append((a[3], b[3], matched))
    return out
