"""Fitting on internal representations (round 6; Trevor's hypothesis).

In-context learning in transformers looks like a gradient-descent / ridge fit on internal features. This route
does exactly that with fixed, hand-built feature maps instead of learned ones:

  grids (same shape)   each cell -> ~300 features (its colour, neighbours, rays, mirrors, object size, position,
                       ... one-hot where categorical); ridge to the one-hot output colour; argmax decodes.
  lists (same length)  each element -> features (value, index, neighbours, list statistics, rank, count);
                       ridge to the output element; rounding decodes.
  int -> int           features of the number (value, square, digits, digit sum, reversal, residues, bits).
  list -> int          features of the list (length, sum, min, max, ends, mean, median, positional sums, counts).

Confidence: leave-one-example-out (exact outputs), times the same description-length factor as the program
search, with the ridge fit's effective degrees of freedom (trace of the hat matrix) x 6 bits as its size.
fit_any(examples) -> (predict, info) or (None, info).
"""
import math
import numpy as np
from .compose import freeze, kind, _bits_value

LAM = 1.0


def ridge(X, Y, lam=LAM):
    """W minimising |XW - Y|^2 + lam |W|^2 (dual form when fewer rows than columns); returns W, dof."""
    X = np.asarray(X, float); Y = np.asarray(Y, float)
    n, d = X.shape
    if n <= d:
        K = X @ X.T
        A = np.linalg.solve(K + lam * np.eye(n), Y)
        W = X.T @ A
        ev = np.linalg.eigvalsh(K)
    else:
        W = np.linalg.solve(X.T @ X + lam * np.eye(d), X.T @ Y)
        ev = np.linalg.eigvalsh(X.T @ X)
    dof = float(np.sum(ev / (ev + lam)))
    return W, dof


# ---------------------------------------------------------------- feature maps
def _onehot(v, lo=-1, hi=9):
    o = np.zeros(hi - lo + 1)
    if lo <= v <= hi:
        o[int(v) - lo] = 1
    return o


def grid_cell_features(g):
    from .grids import features
    F, bg = features(np.asarray(g))
    names = sorted(F)
    H, W = np.asarray(g).shape
    cat = [n for n in names if n in ("c", "n", "s", "e", "w", "nw", "ne", "sw", "se", "mir_lr", "mir_ud", "transp", "ray_l", "ray_r",
                                     "ray_u", "ray_d", "ray_ul", "ray_ur", "ray_dl", "ray_dr", "row_color", "col_color", "maj8",
                                     "between_h", "between_v")]
    num = [n for n in names if n not in cat]
    rows = []
    for i in range(H):
        for j in range(W):
            v = [_onehot(F[n][i, j]) for n in cat]
            v.append(np.array([float(F[n][i, j]) for n in num]) / 10.0)
            v.append(np.ones(1))
            rows.append(np.concatenate(v))
    return np.array(rows)


def list_elem_features(l):
    l = list(l)
    n = len(l)
    a = np.array(l, float)
    srt = sorted(l)
    rows = []
    for i, x in enumerate(l):
        rows.append([x, i, n - 1 - i, l[i - 1] if i else 0, l[i + 1] if i + 1 < n else 0, l[0], l[-1], a.min(), a.max(), a.sum(),
                     a.mean(), l.count(x), srt.index(x), x % 2, i % 2, l[n - 1 - i], x * x, 1.0])
    return np.array(rows, float)


def int_features(x):
    s = str(abs(x))
    rev = int(s[::-1]) * (1 if x >= 0 else -1)
    return np.array([x, x * x, len(s), sum(map(int, s)), rev, x % 2, x % 3, x % 10, x // 10, bin(abs(x)).count("1"),
                     int(s[0]), int(s[-1]), 1.0], float)


def list_features(l):
    a = np.array(l, float)
    return np.array([len(l), a.sum(), a.min(), a.max(), a[0], a[-1], a.mean(), float(np.median(a)), (a * a).sum(),
                     (a % 2 == 0).sum(), a[::2].sum(), a[1::2].sum(), len(set(l)), a.max() - a.min(), 1.0], float)


# ---------------------------------------------------------------- fitters
def _fit_grid(ex):
    Xs, Ys = [], []
    for x, y in ex:
        X = grid_cell_features(x)
        yv = np.asarray(y).ravel()
        Y = np.zeros((len(yv), 10)); Y[np.arange(len(yv)), np.clip(yv, 0, 9)] = 1
        Xs.append(X); Ys.append(Y)
    X, Y = np.vstack(Xs), np.vstack(Ys)
    W, dof = ridge(X, Y)

    def pred(q):
        q = np.asarray(q)
        P = grid_cell_features(q) @ W
        return freeze(P.argmax(1).reshape(q.shape))
    return pred, dof


def _fit_list(ex):
    X = np.vstack([list_elem_features(x) for x, _ in ex]); Y = np.concatenate([np.array(y, float) for _, y in ex])
    W, dof = ridge(X, Y[:, None], lam=1e-3)

    def pred(q):
        v = list_elem_features(q) @ W[:, 0]
        r = np.round(v)
        return None if np.abs(v - r).max() > 0.25 else tuple(int(t) for t in r)
    return pred, dof


def _fit_scalar(feat, ex):
    X = np.vstack([feat(x) for x, _ in ex]); Y = np.array([float(y) for _, y in ex])
    W, dof = ridge(X, Y[:, None], lam=1e-3)

    def pred(q):
        v = float(feat(q) @ W[:, 0])
        return int(round(v)) if abs(v - round(v)) < 0.25 else None
    return pred, dof


def route(ex):
    """Which representation applies to these examples."""
    xs = [freeze(x) for x, _ in ex]; ys = [freeze(y) for _, y in ex]
    if all(kind(x) == "grid" and kind(y) == "grid" for x, y in zip(xs, ys)):
        if all(np.asarray(x).shape == np.asarray(y).shape for x, y in zip(xs, ys)):
            return "grid"
        return None
    if all(kind(x) == "list" and kind(y) == "list" and len(x) == len(y) and x and all(isinstance(v, int) for v in x + y) for x, y in zip(xs, ys)):
        return "list"
    if all(kind(x) == "int" and kind(y) == "int" for x, y in zip(xs, ys)):
        return "int"
    if all(kind(x) == "list" and x and all(isinstance(v, int) for v in x) and kind(y) == "int" for x, y in zip(xs, ys)):
        return "list_int"
    return None


USE_LEARNED = False  # round 7 (off by default: measured no gain, costs time): grid cells use the features learned across tasks (icl.learnfeat) when available


def _fit(r, ex):
    if r == "grid":
        if USE_LEARNED:
            from .learnfeat import selected_ops, fit_grid_learned
            if selected_ops():
                m, dof = fit_grid_learned(ex)
                return m.predict, dof
        return _fit_grid(ex)
    if r == "list":
        return _fit_list(ex)
    if r == "int":
        return _fit_scalar(int_features, ex)
    return _fit_scalar(list_features, ex)


def fit_any(examples, query=None):
    """Returns (answer or None, info): info has route, loo (hits, trials), dof, confidence."""
    ex = [(freeze(x), freeze(y)) for x, y in examples]
    r = route(ex)
    info = {"route": r, "loo": (0, 0), "dof": None, "confidence": 0.0}
    if r is None or len(ex) < 2:
        return None, info
    try:
        pred, dof = _fit(r, ex)
    except Exception:
        return None, info
    h = 0
    for i in range(len(ex)):
        try:
            p, _ = _fit(r, ex[:i] + ex[i + 1:])
            h += p(ex[i][0]) == ex[i][1]
        except Exception:
            pass
    db = sum(_bits_value(y) for _, y in ex)
    pb = 6.0 * dof
    conf = (h + 1) / (len(ex) + 2) / (1 + math.exp(max(-50.0, min(50.0, -(db - pb + 6.0) / 2.0))))
    info.update(loo=(h, len(ex)), dof=round(dof, 1), confidence=conf, db=db, pb=pb)
    ans = None
    if query is not None:
        try:
            ans = pred(freeze(query))
        except Exception:
            ans = None
    return (None if ans is None else ans), info
