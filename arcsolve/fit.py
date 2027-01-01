"""Test-time fitting ("in-context learning" by fitting): a small predictor is fitted on the task's own
demonstration pairs, over per-cell feature maps, and used when it also predicts each demonstration from
the others (leave-one-demo-out).

Per cell: the 59 cell-table features (colour, neighbours, first colour along 8 rays, row/column sets,
object size/rank/border/holes/shape/position, enclosure, region size, parities, coordinates from each
side) plus distance to the nearest cell of every colour, mirror-position colours (left-right, up-down,
transpose, 180 degrees) and row/column counts.

The target of a cell is a set of actions that produce its output colour: a constant colour, or "copy
colour feature j" (the cell's own colour, a neighbour, a ray hit, a mirror cell, a row edge ...).

Learner: a binary decision tree over tests "feature j == value", grown greedily (ID3-like, the split
that leaves the most cells explained by one action per side), with every action's cell set held as a
Python integer bitmask, so a split is scored with a few AND and popcount operations. Leaves must be
pure (one action explains every cell in them). Depth <= 5. Unseen feature values at test time simply go
to the "!=" side, so the tree generalises where an exact lookup table cannot.
"""
import time
from .g import shape, bg_of, counts

MAX_DEPTH = 5


def _load_pref():
    """Learned split preference (gen/fit_stats.py): among equally good splits, features whose trees were
    more often right on held-back test pairs of training tasks come first."""
    import json, os
    p = os.path.join(os.path.dirname(__file__), "fitpref.json")
    if not os.path.exists(p):
        return {}
    st = json.load(open(p))
    return {k: (a + 1) / (b + 2) for k, (a, b) in st.items()}


PREF = _load_pref()


def extra_features(g):
    """Distances to the nearest cell of each colour (Chebyshev, capped), mirror colours, counts."""
    h, w = shape(g)
    bg = bg_of(g)
    pos = {}
    for y, r in enumerate(g):
        for x, v in enumerate(r):
            pos.setdefault(v, []).append((y, x))
    cols = sorted(c for c in pos if c != bg)
    rowc = [sum(1 for v in r if v != bg) for r in g]
    colc = [sum(1 for y in range(h) if g[y][x] != bg) for x in range(w)]
    out = []
    for y in range(h):
        for x in range(w):
            ds = []
            for c in range(10):
                if c not in pos or c == bg:
                    ds.append(-1)
                    continue
                d = min(max(abs(y - a), abs(x - b)) for a, b in pos[c] if (a, b) != (y, x)) if len(pos[c]) > 1 or pos[c][0] != (y, x) else -1
                ds.append(min(d, 6))
            mir = (g[y][w - 1 - x], g[h - 1 - y][x], g[x][y] if h == w else -1, g[h - 1 - y][w - 1 - x])
            out.append(tuple(ds) + mir + (min(rowc[y], 6), min(colc[x], 6), len(cols)))
    return out


EXTRA_NAMES = ["d%d" % c for c in range(10)] + ["mlr", "mud", "mT", "m180", "rowc", "colc", "ncols"]


def features(g):
    from .families import cell_features
    base = cell_features(g)
    ex = extra_features(g)
    return [a + b for a, b in zip(base, ex)]


def _color_feats():
    from .families import COLOR_FEATS, FEAT_NAMES
    n = len(FEAT_NAMES)
    return list(COLOR_FEATS) + [n + 10, n + 11, n + 12, n + 13]


def _names():
    from .families import FEAT_NAMES
    return list(FEAT_NAMES) + EXTRA_NAMES


class Tree:
    def __init__(self, node):
        self.node = node

    def predict(self, f):
        nd = self.node
        while nd[0] == "split":
            _, j, v, yes, no = nd
            nd = yes if f[j] == v else no
        act = nd[1]
        if act[0] not in ("const", "copy"):
            return act
        kind, a = act
        if kind == "const":
            return a
        val = f[a]
        return val if isinstance(val, int) and 0 <= val <= 9 else None

    def size(self, nd=None):
        nd = nd or self.node
        return 1 if nd[0] == "leaf" else self.size(nd[3]) + self.size(nd[4])

    def describe(self, nd=None, names=None):
        names = names or _names()
        nd = nd or self.node
        if nd[0] == "leaf":
            if nd[1][0] not in ("const", "copy"):
                return "/".join(map(str, nd[1]))
            k, a = nd[1]
            return str(a) if k == "const" else "copy:" + names[a]
        return f"({names[nd[1]]}={nd[2]}?{self.describe(nd[3], names)}:{self.describe(nd[4], names)})"


def fit_tree(F, Y, deadline, max_depth=MAX_DEPTH):
    """F: list of feature tuples, Y: target colours. Returns a Tree or None."""
    n = len(F)
    if n == 0:
        return None
    full = (1 << n) - 1
    CF = _color_feats()
    # action masks
    acts = {}
    for c in set(Y):
        m = 0
        for i, y in enumerate(Y):
            if y == c:
                m |= 1 << i
        acts[("const", c)] = m
    for j in CF:
        m = 0
        for i, (f, y) in enumerate(zip(F, Y)):
            if f[j] == y:
                m |= 1 << i
        if m:
            acts[("copy", j)] = m
    # prefer copying the cell's own colour, then constants, then other copies (simpler first)
    order = sorted(acts, key=lambda a: (a != ("copy", 0), a[0] == "copy", a[1]))
    return grow_tree(F, acts, order, deadline, max_depth)


def grow_tree(F, acts, order, deadline, max_depth=MAX_DEPTH, use_pref=True):
    """Generic pure-leaf decision tree. acts: action -> bitmask of samples it explains."""
    n = len(F)
    full = (1 << n) - 1
    nf = len(F[0])
    names = _names() if (PREF and use_pref) else None
    pref = [PREF.get(names[j], 0.0) if names and j < len(names) else 0.0 for j in range(nf)]
    splits = []
    for j in range(nf):
        vals = {}
        for i, f in enumerate(F):
            v = f[j]
            try:
                vals[v] = vals.get(v, 0) | (1 << i)
            except TypeError:
                break
        else:
            if 1 < len(vals) <= 40:
                for v, m in vals.items():
                    splits.append((j, v, m))

    def best_action(S):
        pc = bin(S).count("1")
        best, bc = None, -1
        for a in order:
            c = bin(acts[a] & S).count("1")
            if c > bc:
                best, bc = a, c
                if c == pc:
                    break
        return best, bc, pc

    def grow(S, depth):
        if time.process_time() > deadline:
            raise TimeoutError
        a, c, pc = best_action(S)
        if c == pc:
            return ("leaf", a)
        if depth >= max_depth:
            return None
        best = None
        for j, v, m in splits:
            yes = S & m
            if not yes or yes == S:
                continue
            no = S & ~m
            sc = best_action(yes)[1] + best_action(no)[1]
            if best is None or sc > best[0] or (sc == best[0] and pref[j] > pref[best[1]]):
                best = (sc, j, v, yes, no)
        if best is None:
            return None
        _, j, v, yes, no = best
        l = grow(yes, depth + 1)
        if l is None:
            return None
        r = grow(no, depth + 1)
        if r is None:
            return None
        return ("split", j, v, l, r)

    try:
        node = grow(full, 0)
    except TimeoutError:
        return None
    return Tree(node) if node else None


def _apply(tree, g, feats):
    h, w = shape(g)
    vals = []
    for f in feats:
        v = tree.predict(f)
        if v is None:
            return None
        vals.append(v)
    return tuple(tuple(vals[i * w:(i + 1) * w]) for i in range(h))


def fit_cells(tin, tout, qs, deadline):
    """Family: yields (priority, method, predictions)."""
    if not all(shape(a) == shape(b) for a, b in zip(tin, tout)) or len(tin) < 2:
        return
    if sum(len(a) * len(a[0]) for a in tin) > 3000:
        return
    feats = [features(a) for a in tin]
    Ys = [[v for r in b for v in r] for b in tout]
    F = [f for fs in feats for f in fs]
    Y = [y for ys in Ys for y in ys]
    tree = fit_tree(F, Y, deadline)
    if tree is None:
        return
    qf = [features(q) for q in qs]
    preds = [_apply(tree, q, f) for q, f in zip(qs, qf)]
    if any(p is None for p in preds):
        return
    # leave-one-demo-out: refit without demonstration j, predict j
    loo = True
    for j in range(len(tin)):
        Fj = [f for i, fs in enumerate(feats) if i != j for f in fs]
        Yj = [y for i, ys in enumerate(Ys) if i != j for y in ys]
        tj = fit_tree(Fj, Yj, deadline)
        if tj is None or _apply(tj, tin[j], feats[j]) != tout[j]:
            loo = False
            break
    size = tree.size()
    yield (21 + size if loo else 48 + size), ("fit:tree" if loo else "fit:tree-weak") + ":" + tree.describe()[:60], preds


def fit_objects(tin, tout, qs, deadline):
    """Object-level fitting: a decision tree over object features chooses each object's action (keep,
    delete, recolour, recolour from surroundings, move, slide, view), for every segmentation."""
    from .families import _obj_rows, _obj_actions, _obj_render
    if not all(shape(a) == shape(b) for a, b in zip(tin, tout)) or len(tin) < 2:
        return
    for diag, multi in ((False, False), (True, False), (True, True)):
        if time.process_time() > deadline:
            return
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

        def train(idx):
            F, S = [], []
            for i in idx:
                a, b, bg, rows, acts = data[i]
                for (o, f), ac in zip(rows, acts):
                    F.append(f)
                    S.append(ac)
            am = {}
            for k, ac in enumerate(S):
                for x in ac:
                    am[x] = am.get(x, 0) | (1 << k)
            if all(x == ("keep",) for x in am) or not F:
                return None
            order = sorted(am, key=lambda x: (x != ("keep",), str(x)))
            return grow_tree(F, am, order, deadline, 4, use_pref=False)

        def render(tree, g, bg, rows):
            plan = [(o, tree.predict(f)) for o, f in rows]
            return _obj_render(g, bg, plan)

        tree = train(range(len(data)))
        if tree is None:
            continue
        if not all(render(tree, a, bg, rows) == b for a, b, bg, rows, acts in data):
            continue
        preds = [render(tree, q, bg, rows) for q, (bg, rows) in zip(qs, qrows)]
        if any(p is None for p in preds):
            continue
        loo = True
        for j in range(len(data)):
            tj = train([i for i in range(len(data)) if i != j])
            a, b, bg, rows, acts = data[j]
            if tj is None or render(tj, a, bg, rows) != b:
                loo = False
                break
        from .families import OBJ_FEATS
        yield (18 + tree.size() if loo else 46 + tree.size()), ("fit:objtree" if loo else "fit:objtree-weak") + \
            f":{diag}{multi}:" + tree.describe(names=OBJ_FEATS)[:50], preds
        return


def fit_backoff(F, Y, K=6):
    """Nearest-neighbour fitting with back-off ("attention over the demonstration cells"): features are
    ranked by how pure the actions are within each of their values; a cell is matched to demonstration
    cells that agree on the top-k features, with k lowered until a match exists; the action common to
    all matched cells is applied. Returns a predictor f(features) -> colour or None."""
    CF = _color_feats()
    n = len(F)
    nf = len(F[0])
    sets = []
    for f, y in zip(F, Y):
        s = {("const", y)}
        for j in CF:
            if f[j] == y:
                s.add(("copy", j))
        sets.append(s)
    weights = []
    for j in range(nf):
        groups = {}
        try:
            for i in range(n):
                groups.setdefault(F[i][j], []).append(i)
        except TypeError:
            weights.append(-1)
            continue
        if len(groups) <= 1:
            weights.append(-1)
            continue
        expl = 0
        for idx in groups.values():
            from collections import Counter
            c = Counter(a for i in idx for a in sets[i])
            expl += c.most_common(1)[0][1]
        weights.append(expl / n - 0.001 * len(groups) / n)
    top = [j for j in sorted(range(nf), key=lambda j: -weights[j]) if weights[j] > 0][:K]
    if not top:
        return None
    tables = []
    for k in range(len(top), 0, -1):
        tab = {}
        for f, s in zip(F, sets):
            key = tuple(f[j] for j in top[:k])
            tab[key] = tab[key] & s if key in tab else set(s)
        tables.append((top[:k], tab))

    def pred(f):
        for cols, tab in tables:
            s = tab.get(tuple(f[j] for j in cols))
            if s is None:
                continue
            if not s:
                return None
            a = sorted(s, key=lambda a: (a != ("copy", 0), a[0] == "copy", str(a[1])))[0]
            if a[0] == "const":
                return a[1]
            v = f[a[1]]
            return v if isinstance(v, int) and 0 <= v <= 9 else None
        return None
    return pred


def fit_knn(tin, tout, qs, deadline):
    if not all(shape(a) == shape(b) for a, b in zip(tin, tout)) or len(tin) < 2:
        return
    if sum(len(a) * len(a[0]) for a in tin) > 3000:
        return
    feats = [features(a) for a in tin]
    Ys = [[v for r in b for v in r] for b in tout]

    def train(idx):
        return fit_backoff([f for i in idx for f in feats[i]], [y for i in idx for y in Ys[i]])

    def run(p, g, fs):
        if p is None:
            return None
        vals = [p(f) for f in fs]
        if any(v is None for v in vals):
            return None
        w = len(g[0])
        return tuple(tuple(vals[i * w:(i + 1) * w]) for i in range(len(g)))
    p = train(range(len(tin)))
    if p is None or any(run(p, a, fs) != b for a, fs, b in zip(tin, feats, tout)):
        return
    preds = [run(p, q, features(q)) for q in qs]
    if any(x is None for x in preds):
        return
    for j in range(len(tin)):
        if time.process_time() > deadline:
            return
        pj = train([i for i in range(len(tin)) if i != j])
        if run(pj, tin[j], feats[j]) != tout[j]:
            return            # only offered when leave-one-demo-out holds
    yield 27, "fit:knn", preds
