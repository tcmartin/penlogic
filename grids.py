"""Infer short grid programs from pairs. No task identifier or test answer enters search."""

from collections import Counter
from itertools import product


def grid(g):
    return tuple(map(tuple, g))


def shape(g):
    return len(g), len(g[0])


def flat(g):
    return (v for row in g for v in row)


def colors(g):
    return Counter(flat(g))


def paint(g, f):
    return tuple(tuple(f(v) for v in r) for r in g)


def view(g, i):
    if i & 4:
        g = tuple(zip(*g))
    if i & 2:
        g = g[::-1]
    if i & 1:
        g = tuple(r[::-1] for r in g)
    return g


def crop(g, points, mask=False):
    ys, xs = zip(*points)
    return tuple(
        tuple(
            g[y][x] if not mask or (y, x) in points else 0
            for x in range(min(xs), max(xs) + 1)
        )
        for y in range(min(ys), max(ys) + 1)
    )


def components(g, bg, diagonal, single):
    todo = {(y, x) for y, r in enumerate(g) for x, v in enumerate(r) if v != bg}
    for p in sorted(todo):
        if p not in todo:
            continue
        todo.remove(p)
        stack = [p]
        group = {p}
        while stack:
            y, x = stack.pop()
            for a, b in product((-1, 0, 1), repeat=2):
                if a * b and not diagonal:
                    continue
                t = y + a, x + b
                if t in todo and (not single or g[y][x] == g[y + a][x + b]):
                    stack.append(t)
                    group.add(t)
                    todo.remove(t)
        yield group


def panels(g):
    for axis in range(2):
        z = view(g, 4 * axis)
        for gap in (0, 1):
            for n in (2, 3, 4):
                k, r = divmod(len(z) + gap, n)
                if r or k <= gap:
                    continue
                yield (axis, gap, n), [
                    view(z[j * k : (j + 1) * k - gap], 4 * axis) for j in range(n)
                ]


def variants(g, target):
    h, w = shape(g)
    oh, ow = target
    freq = colors(g)
    common = freq.most_common()[0][0]
    for i in range(8):
        z = view(g, i)
        a, b = shape(z)
        if (a, b) == target:
            yield ("view", i), z
        if oh % a == 0 and ow % b == 0 and (oh, ow) != (a, b):
            m, n = oh // a, ow // b
            yield ("scale", i, m, n), tuple(
                tuple(v for v in r for _ in range(n)) for r in z for _ in range(m)
            )
            yield ("tile", i, m, n), tuple(r * n for r in z) * m
            if max(m, n) <= 4:
                yield ("mirror", i, m, n), tuple(
                    sum((view(z, 2 * (j % 2) + l % 2)[y] for l in range(n)), ())
                    for j in range(m)
                    for y in range(a)
                )
    if (oh, ow) == (h * w, h * w) and h == w:
        for kind in (0, 1):
            yield ("nested", kind), tuple(
                tuple((v if kind else u) if u and v else 0 for u in row for v in sub)
                for row in g
                for sub in g
            )
    if target == (h, w):
        for axis in range(2):
            z = view(g, axis * 4)
            for rev in (False, True):
                packed = tuple(tuple(sorted(r, key=bool, reverse=rev)) for r in z)
                yield ("pack", axis, rev), view(packed, axis * 4)
        for i in range(1, 8):
            z = view(g, i)
            if shape(z) == target:
                yield ("overlay", i), tuple(
                    tuple(a or b for a, b in zip(r, s)) for r, s in zip(g, z)
                )
    for key, parts in panels(g):
        if shape(parts[0]) != target:
            continue
        for i, p in enumerate(parts):
            yield ("panel", key, i), p
        yield ("panel-palette", key), tuple(tuple(zip(*rows)) for rows in zip(*parts))
        yield ("panel-binary", key), tuple(
            tuple(tuple(bool(v) for v in vs) for vs in zip(*rows))
            for rows in zip(*parts)
        )
        for rev in (False, True):
            ps = parts[::-1] if rev else parts
            yield ("union", key, rev), tuple(
                tuple(next((v for v in vs if v), 0) for vs in zip(*rows))
                for rows in zip(*ps)
            )
    if target == (1, 1):
        for name, value in [
            ("mode", common),
            ("rare", freq.most_common()[-1][0]),
            ("center", g[h // 2][w // 2]),
            ("foreground", next((x for x, _ in freq.most_common() if x), 0)),
        ]:
            yield (name,), ((value,),)
    if oh > h or ow > w:
        return
    for name, bg in [("zero", 0), ("mode", common)]:
        points = {(y, x) for y, r in enumerate(g) for x, v in enumerate(r) if v != bg}
        if not points:
            continue
        yield ("trim", name), crop(g, points)
        for diag, single in product((False, True), repeat=2):
            groups = list(components(g, bg, diag, single))
            cache = {}
            for prop, vals in [
                ("size", list(map(len, groups))),
                ("variety", [len({g[y][x] for y, x in p}) for p in groups]),
                ("order", list(range(len(groups)))),
            ]:
                for select in (min, max):
                    j = vals.index(select(vals))
                    for mask in (False, True):
                        if (j, mask) not in cache:
                            cache[j, mask] = crop(g, groups[j], mask)
                        yield (
                            "component",
                            name,
                            diag,
                            single,
                            prop,
                            select.__name__,
                            mask,
                        ), cache[j, mask]


def possible_dims(g, pairs):
    h, w = shape(g)
    for flip in (False, True):
        dims = [shape(a)[::-1] if flip else shape(a) for a, b in pairs]
        sizes = [shape(b) for a, b in pairs]
        guess = []
        for k, v in enumerate((w, h) if flip else (h, w)):
            a, b = dims[0][k], sizes[0][k]
            options = []
            if (
                all(d[k] * b == s[k] * a for d, s in zip(dims, sizes))
                and v * b % a == 0
            ):
                options.append(v * b // a)
            if all(s[k] == b for s in sizes):
                options.append(b)
            if all(d[k] - s[k] == a - b for d, s in zip(dims, sizes)):
                options.append(v - a + b)
            if all(d[k] ** 2 == s[k] for d, s in zip(dims, sizes)):
                options.append(v * v)
            guess.append(options)
        for dim in product(*guess):
            if 1 <= min(dim) and max(dim) <= 30:
                yield dim


def programs(pairs):
    alive = None
    for a, b in pairs:
        new = {}
        for key, z in variants(a, shape(b)):
            if shape(z) != shape(b) or (alive is not None and key not in alive):
                continue
            mapping = {} if alive is None else alive[key].copy()
            for x, y in zip(flat(z), flat(b)):
                if mapping.setdefault(x, y) != y:
                    break
            else:
                new[key] = mapping
        alive = new
        if not alive:
            break
    return sorted(alive.items(), key=lambda p: sum(x != y for x, y in p[1].items()))


def apply(programs, g, pairs):
    if not programs:
        return
    options = {}
    for target in dict.fromkeys(possible_dims(g, pairs)):
        for key, z in variants(g, target):
            if shape(z) == target:
                options[key] = z
    # Component and trim operations have data-dependent output size.
    if any(k[0] in ("trim", "component") for k, m in programs):
        for k, z in variants(g, shape(g)):
            if k[0] in ("trim", "component"):
                options[k] = z
    for key, m in programs:
        if key not in options:
            continue
        z = options[key]
        if any(isinstance(x, tuple) and x not in m for x in flat(z)):
            continue
        return paint(z, lambda x: m.get(x, x)), key


def solve_task(demos, queries):
    pairs = [(grid(a), grid(b)) for a, b in demos]
    rules = programs(pairs)
    out = []
    model = None
    for q in queries:
        g = grid(q)
        result = apply(rules, g, pairs)
        if not result and all(shape(a) == shape(b) for a, b in pairs):
            if model is None:
                model = learn_cells(pairs)
            result = fill(model, g), ("cells",)
        out.append(result or (g, ("identity-fallback",)))
    return out


def features(g):
    """Categorical descriptors of each cell, its rays, and the object containing it."""
    h, w = shape(g)
    freq = colors(g)
    obj = {}
    for diag in (False, True):
        for group in components(g, -1, diag, True):
            ys, xs = zip(*group)
            top, left, bottom, right = min(ys), min(xs), max(ys), max(xs)
            edge = top == 0 or left == 0 or bottom == h - 1 or right == w - 1
            dh, dw = bottom - top + 1, right - left + 1
            for y, x in group:
                obj[y, x, diag] = (
                    len(group),
                    edge,
                    dh,
                    dw,
                    len(group) == dh * dw,
                    y - top,
                    x - left,
                    bottom - y,
                    right - x,
                    dh == dw,
                )
    for y, row in enumerate(g):
        for x, v in enumerate(row):
            f = [
                v,
                int(v != 0),
                freq[v],
                freq[v] == max(freq.values()),
                freq[v] == min(freq.values()),
            ]
            f.extend(obj[y, x, False])
            f.extend(obj[y, x, True])
            local = []
            for dy, dx in (
                (0, 1),
                (0, -1),
                (1, 0),
                (-1, 0),
                (1, 1),
                (-1, -1),
                (1, -1),
                (-1, 1),
            ):
                ray = []
                a, b = y + dy, x + dx
                while 0 <= a < h and 0 <= b < w:
                    ray.append(g[a][b])
                    a += dy
                    b += dx
                first = ray[0] if ray else -1
                local.append(first)
                f.extend(
                    [
                        first,
                        first == v,
                        first > 0,
                        next((c for c in ray if c), 0),
                        next((c for c in ray if c != v), -1),
                        sum(c != 0 for c in ray),
                        len(set(ray)),
                    ]
                )
            for block in (local[:4], local, row, [r[x] for r in g]):
                tally = Counter(block)
                f.extend(
                    [
                        len(tally),
                        tally[v],
                        sum(c > 0 for c in block),
                        max(block),
                        min(block),
                        next((c for c, _ in tally.most_common() if c > 0), 0),
                    ]
                )
            f.extend(
                [
                    y,
                    x,
                    h - y - 1,
                    w - x - 1,
                    min(y, h - y - 1),
                    min(x, w - x - 1),
                    y % 2,
                    x % 2,
                    (x + y) % 2,
                    g[h - 1 - y][x],
                    g[y][w - 1 - x],
                    g[h - 1 - y][w - 1 - x],
                ]
            )
            yield tuple(f)


def tree(data, depth=0):
    # Greedy multiway categorical splits. Penalize large numbers of branches.
    labels = Counter(y for _, y in data)
    default, count = labels.most_common(1)[0]
    if count == len(data) or depth == 9:
        return default
    best = sum(c * c for c in labels.values()) / len(data)
    selected = None
    for i in range(len(data[0][0])):
        counts = {}
        for row, label in data:
            val = row[i]
            if val not in counts:
                counts[val] = {}
            bin = counts[val]
            bin[label] = bin.get(label, 0) + 1
        if len(counts) < 2:
            continue
        score = sum(
            sum(c * c for c in d.values()) / sum(d.values()) for d in counts.values()
        ) - 0.25 * (len(counts) - 1)
        if score > best + 1e-7:
            best = score
            selected = i
    if selected is None:
        return default
    groups = {}
    for row, label in data:
        groups.setdefault(row[selected], []).append((row, label))
    return selected, default, {k: tree(v, depth + 1) for k, v in groups.items()}


def classify(node, row):
    while isinstance(node, tuple):
        i, default, children = node
        node = children.get(row[i], default)
    return node


def learn_cells(pairs):
    data = [(row, v) for g, b in pairs for row, v in zip(features(g), flat(b))]
    direct = tree(data)
    # A second encoding represents "leave this cell alone" as a single action.
    edits = tree([(r, -1 if r[0] == v else v) for r, v in data])

    def error(t):
        return sum(
            (r[0] if p < 0 else p) != v for r, v in data for p in [classify(t, r)]
        )

    return min([edits, direct], key=error)


def fill(t, g):
    h, w = shape(g)
    cells = [row[0] if p < 0 else p for row in features(g) for p in [classify(t, row)]]
    return tuple(tuple(cells[i : i + w]) for i in range(0, h * w, w))
