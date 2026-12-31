"""Search via intermediate representations. Only terminal agreement earns credit."""

from collections import Counter, defaultdict
from itertools import product
import grids as base
from grids import grid, flat, shape, view, crop, components, colors, paint


def blocks(g):
    # Nonempty gaps between solid separator lines.
    for c in colors(g):
        spans = []
        for t in (g, view(g, 4)):
            cuts = (
                [-1] + [i for i, r in enumerate(t) if all(v == c for v in r)] + [len(t)]
            )
            spans.append([(a + 1, b) for a, b in zip(cuts, cuts[1:]) if b > a + 1])
        ys, xs = spans
        if not ys or not xs or len(ys) * len(xs) < 2:
            continue
        yield c, tuple(
            tuple(tuple(r[l:b] for r in g[u:v]) for l, b in xs) for u, v in ys
        )


def intermediate(g):
    h, w = shape(g)
    freq = colors(g)
    bg = freq.most_common()[0][0]
    yield ("raw",), g
    for i, z in enumerate((g, view(g, 4))):
        for mode in range(3):
            rows = tuple(
                r
                for j, r in enumerate(z)
                if (
                    len(set(r)) > 1
                    if mode == 0
                    else (
                        any(v != bg for v in r)
                        if mode == 1
                        else (not j or z[j - 1] != r)
                    )
                )
            )
            if rows:
                yield ("strip", i, mode), view(rows, 4 * i)
    for mode in range(3):
        z = g
        for _ in range(2):
            z = tuple(
                zip(
                    *(
                        r
                        for j, r in enumerate(z)
                        if (
                            len(set(r)) > 1
                            if mode == 0
                            else (
                                any(v != bg for v in r)
                                if mode == 1
                                else (not j or z[j - 1] != r)
                            )
                        )
                    )
                )
            )
            if not z:
                break
        if z:
            yield ("both", mode), z
    for c, parts in blocks(g):
        for name, fn in [
            ("most", lambda p: colors(p).most_common()[0][0]),
            ("rare", lambda p: colors(p).most_common()[-1][0]),
            ("ink", lambda p: next((x for x in flat(p) if x), 0)),
            ("count", lambda p: sum(bool(x) for x in flat(p))),
            ("palette", lambda p: len(colors(p))),
        ]:
            yield ("regions", name), tuple(tuple(fn(p) for p in row) for row in parts)
        ps = list(flat(parts))
        if len(set(map(shape, ps))) == 1:
            for name, fn in [
                ("ink", lambda p: sum(bool(x) for x in flat(p))),
                ("variety", lambda p: len(colors(p))),
                ("repeat", Counter(ps).get),
                ("sym", lambda p: sum(view(p, i) == p for i in range(1, 8))),
            ]:
                for take in (max, min):
                    yield ("pick", name, take.__name__), take(ps, key=fn)
    if min(h, w) > 2:
        yield ("inside",), tuple(r[1:-1] for r in g[1:-1])
    for rank, c in enumerate(freq):
        pts = {(y, x) for y, r in enumerate(g) for x, v in enumerate(r) if v == c}
        box = crop(g, pts)
        keys = [("color", c)]
        if c == bg:
            keys.append(("bg",))
        if freq[c] == min(freq.values()):
            keys.append(("rare",))
        for k in keys:
            yield k + ("box",), box
            if min(shape(box)) > 2:
                yield k + ("hole",), tuple(r[1:-1] for r in box[1:-1])
            if c != bg:
                yield k + ("mask",), paint(g, lambda x: x if x == c else bg)
    for diag in (True, False):
        groups = list(components(g, bg, diag, True))
        if not groups:
            continue

        def area(p):
            y, x = zip(*p)
            return (max(y) - min(y) + 1) * (max(x) - min(x) + 1)

        for prop, fn in [
            ("area", area),
            ("count", len),
            ("empty", lambda p: area(p) - len(p)),
            ("density", lambda p: len(p) / area(p)),
        ]:
            for take in (max, min):
                chosen = take(groups, key=fn)
                yield ("piece", diag, prop, take.__name__), crop(g, chosen)
                value = fn(chosen)
                points = set().union(*(p for p in groups if fn(p) == value))
                yield ("select", diag, prop, take.__name__), tuple(
                    tuple(v if (y, x) in points else bg for x, v in enumerate(r))
                    for y, r in enumerate(g)
                )


def compose(pairs, queries):
    # Enumerate first steps without testing similarity to the target.
    stages = [dict(intermediate(g)) for g, _ in pairs]
    seen = set()
    for k in stages[0]:
        if any(k not in d for d in stages):
            continue
        mids = tuple(d[k] for d in stages)
        if mids in seen:
            continue
        seen.add(mids)
        for i in range(8):
            if not all(
                shape(a)[:: (-1 if i & 4 else 1)] == shape(b)
                for a, (_, b) in zip(mids, pairs)
            ):
                continue
            m = {}
            ok = True
            for a, (_, b) in zip(mids, pairs):
                for x, y in zip(flat(view(a, i)), flat(b)):
                    if m.setdefault(x, y) != y:
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                continue
            zs = [dict(intermediate(g)).get(k) for g in queries]
            if all(zs):
                return [paint(view(z, i), lambda v: m.get(v, v)) for z in zs], (
                    "compose",
                    k,
                    i,
                )


def periodic(pairs, qs):
    for missing in range(10):
        if any(
            any(a != b and a != missing for a, b in zip(flat(g), flat(t)))
            for g, t in pairs
        ):
            continue
        for mode in ("mirror", "period"):

            def restore(g):
                h, w = shape(g)
                if mode == "mirror":
                    axes = [
                        view(g, i) for i in range(1, 8) if shape(view(g, i)) == (h, w)
                    ]
                    axes = [
                        v
                        for v in axes
                        if all(
                            a == b or missing in (a, b)
                            for a, b in zip(flat(g), flat(v))
                        )
                    ]
                    return tuple(
                        tuple(
                            (
                                c
                                if c != missing
                                else next(
                                    (v[y][x] for v in axes if v[y][x] != missing), c
                                )
                            )
                            for x, c in enumerate(r)
                        )
                        for y, r in enumerate(g)
                    )
                for dy, dx in sorted(
                    product(range(1, h + 1), range(1, w + 1)), key=lambda p: p[0] * p[1]
                ):
                    if dy * dx > h * w // 2:
                        break
                    m = {}
                    for y, r in enumerate(g):
                        if any(
                            v != missing and m.setdefault((y % dy, x % dx), v) != v
                            for x, v in enumerate(r)
                        ):
                            break
                    else:
                        if len(m) == dy * dx:
                            return tuple(
                                tuple(m[y % dy, x % dx] for x in range(w))
                                for y in range(h)
                            )
                return g

            if all(restore(g) == t for g, t in pairs):
                return [restore(q) for q in qs], ("restore", mode)


def stamp(pairs, qs):
    # Learn the intersection of relative edits around every occurrence of an anchor.
    for bg in (0, colors(pairs[0][0]).most_common()[0][0]):
        for erase in (False, True):
            maps = {}
            for g, t in pairs:
                changes = {
                    (y, x): v
                    for y, r in enumerate(t)
                    for x, v in enumerate(r)
                    if v != bg and (erase or g[y][x] != v)
                }
                if len(changes) > 240:
                    break
                for y, r in enumerate(g):
                    for x, v in enumerate(r):
                        if v == bg:
                            continue
                        if v not in maps:
                            maps[v] = {
                                (a - y, b - x, c) for (a, b), c in changes.items()
                            }
                        else:
                            maps[v] = {
                                d
                                for d in maps[v]
                                if changes.get(
                                    (y + d[0], x + d[1]),
                                    (
                                        d[2]
                                        if not (
                                            0 <= y + d[0] < len(g)
                                            and 0 <= x + d[1] < len(r)
                                        )
                                        else -1
                                    ),
                                )
                                == d[2]
                            }
            else:

                def draw(g):
                    z = [[bg] * len(r) if erase else list(r) for r in g]
                    for y, r in enumerate(g):
                        for x, v in enumerate(r):
                            for dy, dx, c in sorted(maps.get(v, ())):
                                if 0 <= y + dy < len(g) and 0 <= x + dx < len(r):
                                    z[y + dy][x + dx] = c
                    return grid(z)

                if all(draw(g) == t for g, t in pairs):
                    return [draw(q) for q in qs], ("stamp", erase)


def local(pairs, qs):
    for radius in (1, 2, 3):
        for relative in (True, False):
            offsets = list(product(range(-radius, radius + 1), repeat=2))

            def rows(g):
                h, w = shape(g)
                for y, r in enumerate(g):
                    for x, c in enumerate(r):
                        vals = [
                            g[y + a][x + b] if 0 <= y + a < h and 0 <= x + b < w else -1
                            for a, b in offsets
                        ]
                        if relative:
                            ids = {0: 0, -1: -1}
                            yield tuple(ids.setdefault(v, len(ids)) for v in vals), c
                        else:
                            yield tuple(vals), c

            rules = {}
            for g, t in pairs:
                for (k, c), v in zip(rows(g), flat(t)):
                    a = -1 if c == v else v
                    if rules.setdefault(k, a) != a:
                        break
                else:
                    continue
                break
            else:

                def use(g):
                    w = len(g[0])
                    vs = [c if rules.get(k, -1) == -1 else rules[k] for k, c in rows(g)]
                    return grid([vs[i : i + w] for i in range(0, len(vs), w)])

                pred = [use(q) for q in qs]
                if pred != qs:
                    return pred, ("local", radius, relative)


def solve_task(demos, queries):
    pairs = [(grid(g), grid(t)) for g, t in demos]
    qs = list(map(grid, queries))
    rules = base.programs(pairs)
    if rules and all(base.apply(rules, g, pairs) for g in qs):
        return base.solve_task(demos, queries)
    same = all(shape(g) == shape(t) for g, t in pairs)
    for fn in ([periodic, stamp, compose, local] if same else [compose]):
        result = fn(pairs, qs)
        if result:
            pred, key = result
            if all(
                1 <= min(shape(z))
                and max(shape(z)) <= 30
                and all(0 <= x <= 9 for x in flat(z))
                for z in pred
            ):
                return [(z, key) for z in pred]
    return base.solve_task(demos, queries)
