"""Per-task fitting for ARC-style grid pairs: learn a cell-wise rule from the demonstration pairs.

Task learning in the sense of the ICL literature, on grids: every cell of every demonstration input is one
example (features -> output colour). A rule is a decision list of (conjunction of up to two feature tests)
-> (a constant colour, or "copy feature f", e.g. the colour of the mirror cell or of the nearest coloured
cell to the left). The confidence is leave-one-pair-out: refit on the other pairs and require the held-out
output grid to come out exactly.

API:
    pred, info = fit_cellwise(train_pairs)      # train_pairs: [(in_grid, out_grid)], same shape per pair
    out = pred(test_in)                          # numpy grid or None (abstain)
    info["loo"] = (pairs exactly right, pairs tried)
"""
import numpy as np
from collections import Counter, deque

COPY_FEATS = ["c", "n", "s", "e", "w", "mir_lr", "mir_ud", "transp", "ray_l", "ray_r", "ray_u", "ray_d", "row_color", "col_color",
              "maj8", "ray_ul", "ray_ur", "ray_dl", "ray_dr", "between_h", "between_v", "nw", "ne", "sw", "se"]


def _components(G, bg):
    H, W = G.shape
    lab = -np.ones((H, W), int)
    sizes = []
    k = 0
    for i in range(H):
        for j in range(W):
            if lab[i, j] >= 0:
                continue
            col = G[i, j]
            q = deque([(i, j)]); lab[i, j] = k; n = 0
            while q:
                a, b = q.popleft(); n += 1
                for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    x, y = a + da, b + db
                    if 0 <= x < H and 0 <= y < W and lab[x, y] < 0 and G[x, y] == col:
                        lab[x, y] = k; q.append((x, y))
            sizes.append(n); k += 1
    return lab, np.array(sizes)


def features(G):
    """dict name -> (H, W) int array. -1 means 'outside the grid / none'."""
    G = np.asarray(G)
    H, W = G.shape
    vals, cnts = np.unique(G, return_counts=True)
    bg = int(vals[np.argmax(cnts)])
    P = np.pad(G, 1, constant_values=-1)
    F = {"c": G.copy(), "n": P[:-2, 1:-1], "s": P[2:, 1:-1], "w": P[1:-1, :-2], "e": P[1:-1, 2:]}
    F["is_bg"] = (G == bg).astype(int)
    nb8 = [P[1 + di:H + 1 + di, 1 + dj:W + 1 + dj] for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj]
    F["n_same4"] = sum((F[k] == G).astype(int) for k in "nsew")
    F["n_fg8"] = sum(((x != bg) & (x >= 0)).astype(int) for x in nb8)
    st = np.stack(nb8)
    maj = np.full((H, W), -1)
    for i in range(H):
        for j in range(W):
            v = [x for x in st[:, i, j] if x >= 0 and x != bg]
            if v:
                maj[i, j] = Counter(v).most_common(1)[0][0]
    F["maj8"] = maj
    I, J = np.indices((H, W))
    F["row"], F["col"] = I, J
    F["row2"], F["col2"], F["diag2"] = I % 2, J % 2, (I + J) % 2
    F["row3"], F["col3"] = I % 3, J % 3
    F["border"] = ((I == 0) | (J == 0) | (I == H - 1) | (J == W - 1)).astype(int)
    F["mir_lr"] = G[:, ::-1]
    F["mir_ud"] = G[::-1, :]
    F["transp"] = G.T if H == W else np.full((H, W), -1)
    F["nw"], F["ne"], F["sw"], F["se"] = P[:-2, :-2], P[:-2, 2:], P[2:, :-2], P[2:, 2:]
    # rays: colour of the nearest non-background cell in each direction (straight and diagonal)
    for name, (di, dj) in {"ray_l": (0, -1), "ray_r": (0, 1), "ray_u": (-1, 0), "ray_d": (1, 0),
                           "ray_ul": (-1, -1), "ray_ur": (-1, 1), "ray_dl": (1, -1), "ray_dr": (1, 1)}.items():
        R = np.full((H, W), -1)
        for i in range(H):
            for j in range(W):
                x, y = i + di, j + dj
                while 0 <= x < H and 0 <= y < W:
                    if G[x, y] != bg:
                        R[i, j] = G[x, y]
                        break
                    x, y = x + di, y + dj
        F[name] = R
    rowc = np.full((H, W), -1); colc = np.full((H, W), -1)
    for i in range(H):
        v = [x for x in G[i] if x != bg]
        if v:
            rowc[i, :] = Counter(v).most_common(1)[0][0]
    for j in range(W):
        v = [x for x in G[:, j] if x != bg]
        if v:
            colc[:, j] = Counter(v).most_common(1)[0][0]
    F["row_color"], F["col_color"] = rowc, colc
    # between two cells of the same colour on the same row / column (that colour, else -1)
    F["between_h"] = np.where((F["ray_l"] == F["ray_r"]) & (F["ray_l"] >= 0), F["ray_l"], -1)
    F["between_v"] = np.where((F["ray_u"] == F["ray_d"]) & (F["ray_u"] >= 0), F["ray_u"], -1)
    lab, sizes = _components(G, bg)
    F["obj_size"] = np.minimum(sizes[lab], 9)
    fgs = sorted({int(sizes[k]) for k in np.unique(lab[G != bg])}) if (G != bg).any() else []
    F["obj_largest"] = ((G != bg) & (sizes[lab] == (fgs[-1] if fgs else -1))).astype(int)
    F["obj_smallest"] = ((G != bg) & (sizes[lab] == (fgs[0] if fgs else -1))).astype(int)
    F["n_fg4"] = sum(((F[k] != bg) & (F[k] >= 0)).astype(int) for k in "nsew")
    # enclosed background: background components that do not touch the border
    touch = set(lab[0, :]) | set(lab[-1, :]) | set(lab[:, 0]) | set(lab[:, -1])
    F["enclosed"] = ((G == bg) & ~np.isin(lab, list(touch))).astype(int)
    # colour frequency rank of the cell's colour (0 = most common)
    order = {int(v): r for r, v in enumerate(vals[np.argsort(-cnts)])}
    F["c_rank"] = np.vectorize(lambda x: order[int(x)])(G)
    return F, bg


def _table(pairs):
    rows, ys = [], []
    names = None
    for gi, go in pairs:
        F, _ = features(gi)
        if names is None:
            names = sorted(F)
        rows.append(np.stack([F[k].ravel() for k in names], 1))
        ys.append(np.asarray(go).ravel())
    return names, np.concatenate(rows), np.concatenate(ys)


def _outputs(X, names, y):
    """Candidate output rules and which samples each explains: ('const', k) or ('copy', f)."""
    outs = {}
    for f in COPY_FEATS:  # "keep the cell" first, then other copies, then constants: simplest rule wins ties
        if f in names:
            col = X[:, names.index(f)]
            outs[("copy", f)] = (col == y)
    for k in sorted(set(y.tolist())):
        outs[("const", int(k))] = (y == k)
    return outs


DEADLINE = [None]  # round 7: absolute time.time() after which fitting gives up (set by the composition solver)


def _past():
    import time
    return DEADLINE[0] is not None and time.time() > DEADLINE[0]


def fit_declist(pairs, max_rules=8, max_lits=2):
    if _past():
        return None
    names, X, y = _table(pairs)
    outs = _outputs(X, names, y)
    # literals: (feature, value) equality tests, only values that occur
    lits = []
    for fi, f in enumerate(names):
        vs = np.unique(X[:, fi])
        if len(vs) > 12:
            continue
        for v in vs:
            lits.append(((f, int(v)), X[:, fi] == v))
    remaining = np.ones(len(y), bool)
    rules = []
    for _ in range(max_rules):
        if not remaining.any():
            break
        # a default rule that explains everything left
        best = None
        for o, ok in outs.items():
            if ok[remaining].all():
                best = ((), o, remaining.sum())
                break
        if best is not None:
            rules.append(best[:2])
            remaining[:] = False
            break
        cand = None
        for (l1, m1) in lits:
            cov1 = m1 & remaining
            if not cov1.any():
                continue
            for o, ok in outs.items():
                if ok[cov1].all():
                    if cand is None or cov1.sum() > cand[2]:
                        cand = ((l1,), o, cov1.sum(), m1)
        if max_lits >= 2 and (cand is None or cand[2] < remaining.sum() * 0.2):
            for a in range(len(lits)):
                if _past():
                    return None
                l1, m1 = lits[a]
                c1 = m1 & remaining
                if c1.sum() <= (cand[2] if cand else 0):
                    continue
                for b in range(a + 1, len(lits)):
                    l2, m2 = lits[b]
                    if l2[0] == l1[0]:
                        continue
                    cov = c1 & m2
                    n = cov.sum()
                    if n <= (cand[2] if cand else 0):
                        continue
                    for o, ok in outs.items():
                        if ok[cov].all():
                            cand = ((l1, l2), o, n, m1 & m2)
                            break
        if cand is None:
            return None
        lit, o, n, m = cand
        rules.append((lit, o))
        remaining &= ~m
    if remaining.any():
        return None

    def pred(G):
        F, _ = features(G)
        H, W = np.asarray(G).shape
        out = np.full((H, W), -1)
        done = np.zeros((H, W), bool)
        for lit, (kind, v) in rules:
            m = ~done
            for f, val in lit:
                if f not in F:
                    return None
                m = m & (F[f] == val)
            out[m] = v if kind == "const" else F[v][m]
            done |= m
        if not done.all() or (out < 0).any():
            return None
        return out
    pred.rules = rules
    return pred


def fit_cellwise(pairs):
    """Fit on all pairs; confidence from leave-one-pair-out (exact grids)."""
    pairs = [(np.asarray(a), np.asarray(b)) for a, b in pairs]
    if any(a.shape != b.shape for a, b in pairs):
        return None, {"loo": (0, 0), "reason": "shape changes"}
    f = fit_declist(pairs)
    if f is None:
        return None, {"loo": (0, 0), "reason": "no consistent rule list"}
    hits = tries = 0
    for i in range(len(pairs)):
        rest = pairs[:i] + pairs[i + 1:]
        g = fit_declist(rest)
        tries += 1
        if g is not None:
            p = g(pairs[i][0])
            hits += p is not None and np.array_equal(p, pairs[i][1])
    return f, {"loo": (hits, tries), "rules": f.rules}
