"""Contextual rule selection (an ARC-AGI-2 ability): the demonstrations follow two or three different
programs, and a small indicator in the input says which one. For each indicator feature, the demos are
split by its value; a program is searched for each group separately; a test input uses the program of
the group with the same indicator value. Indicators are generic, computed from the input alone.
"""
import time
from collections import Counter
from .g import shape, bg_of, objects


def _indicators():
    def present(c):
        return lambda g: c in {v for r in g for v in r}

    def rarest(g):
        cnt = Counter(v for r in g for v in r)
        m = cnt.most_common()
        return m[-1][0] if len(m) > 1 and m[-1][1] < m[-2][1] else None

    def single_cell_colour(g):
        obs = [o for o in objects(g, bg_of(g), True, False) if o.size == 1]
        cs = {o.color for o in obs}
        return cs.pop() if len(cs) == 1 else None

    def orientation(g):
        h, w = shape(g)
        return (h > w) - (h < w)

    def line_axis(g):
        """Orientation of the longest straight run of one non-background colour."""
        bg = bg_of(g)
        best = (0, None)
        for y, r in enumerate(g):
            run = 1
            for x in range(1, len(r) + 1):
                if x < len(r) and r[x] == r[x - 1] and r[x] != bg:
                    run += 1
                else:
                    if run > best[0] and r[x - 1] != bg:
                        best = (run, "h")
                    run = 1
        for x in range(len(g[0])):
            run = 1
            for y in range(1, len(g) + 1):
                if y < len(g) and g[y][x] == g[y - 1][x] and g[y][x] != bg:
                    run += 1
                else:
                    if run > best[0] and g[y - 1][x] != bg:
                        best = (run, "v")
                    run = 1
        return best[1]

    def corner_colour(g):
        return g[0][0]

    def n_objects_parity(g):
        return len(objects(g, bg_of(g), True, False)) % 2

    def lean(axis, which):
        """Which way an indicator object leans (centre of mass versus the middle of its box)."""
        def f(g):
            bg = bg_of(g)
            obs = objects(g, bg, True, False)
            if len(obs) < 2:
                return None
            o = min(obs, key=lambda o: o.size) if which == "small" else max(obs, key=lambda o: o.size)
            if axis == "x":
                c = sum(x for y, x in o.pts) / o.size - (o.x0 + o.x1 - 1) / 2
            else:
                c = sum(y for y, x in o.pts) / o.size - (o.y0 + o.y1 - 1) / 2
            return (c > 0.05) - (c < -0.05)
        return f

    def lean_colour(axis):
        """Lean of the object of the least common non-background colour."""
        def f(g):
            bg = bg_of(g)
            cnt = Counter(v for r in g for v in r if v != bg)
            if len(cnt) < 2:
                return None
            c0 = cnt.most_common()[-1][0]
            pts = [(y, x) for y, r in enumerate(g) for x, v in enumerate(r) if v == c0]
            ys = [p[0] for p in pts]
            xs = [p[1] for p in pts]
            if axis == "x":
                c = sum(xs) / len(xs) - (min(xs) + max(xs)) / 2
            else:
                c = sum(ys) / len(ys) - (min(ys) + max(ys)) / 2
            return (c > 0.05) - (c < -0.05)
        return f

    out = [("rarest", rarest), ("single", single_cell_colour), ("orient", orientation), ("axis", line_axis),
           ("corner", corner_colour), ("nobj2", n_objects_parity),
           ("lean_sx", lean("x", "small")), ("lean_sy", lean("y", "small")), ("lean_bx", lean("x", "big")),
           ("lean_by", lean("y", "big")), ("lean_cx", lean_colour("x")), ("lean_cy", lean_colour("y"))]
    out += [("has%d" % c, present(c)) for c in range(10)]
    return out


INDICATORS = _indicators()


def switch_search(tin, tout, qs, deadline, transforms, search_fn):
    """Yields (cost, method, predictions)."""
    n = len(tin)
    if n < 3:
        return
    tried = set()
    for name, f in INDICATORS:
        if time.process_time() > deadline:
            return
        try:
            keys = [f(a) for a in tin]
            qkeys = [f(q) for q in qs]
        except Exception:
            continue
        groups = {}
        for i, k in enumerate(keys):
            groups.setdefault(k, []).append(i)
        if not (2 <= len(groups) <= 3) or any(k not in groups for k in qkeys) or None in groups:
            continue
        part = tuple(sorted(tuple(v) for v in groups.values()))
        if part in tried:
            continue
        tried.add(part)
        progs = {}
        for k, idx in groups.items():
            left = deadline - time.process_time()
            if left <= 0.05:
                return
            qi = [j for j, qk in enumerate(qkeys) if qk == k]
            sols = search_fn([tin[i] for i in idx], [tout[i] for i in idx], [qs[j] for j in qi],
                             budget=max(0.05, left / (2 * len(groups))), max_depth=2, transforms=transforms)
            if not sols:
                break
            progs[k] = (sols[0], qi)
        if len(progs) != len(groups):
            continue
        preds = [None] * len(qs)
        for k, (sol, qi) in progs.items():
            for j, p in zip(qi, sol[2]):
                preds[j] = p
        if any(p is None for p in preds):
            continue
        singletons = sum(1 for idx in groups.values() if len(idx) == 1)
        cost = sum(sol[0] for sol, qi in progs.values()) + 3 * singletons
        method = "switch:%s:" % name + "|".join(">".join(sol[1]) or "id" for sol, qi in progs.values())
        yield cost, method, preds
        return
