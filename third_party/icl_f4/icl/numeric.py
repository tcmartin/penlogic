"""In-context function learning on vectors: x in R^d (or {0,1}^d) -> y.

What transformers are reported to implement in context (von Oswald 2023, Akyurek 2022, Garg 2022) written
as plain code, plus the classic learners for the classes Garg et al. tested (sparse linear, decision trees)
and boolean concepts. Every learner is fit(X, y) -> predict(Xq). Selection between them is by leave-one-out
on the in-context examples (closed form for ridge, refits for the rest).
"""
import numpy as np
from itertools import combinations


# ---------------------------------------------------------------- regression learners
def mean_fit(X, y):
    m = y.mean()
    return lambda Q: np.full(len(Q), m)


def ridge_fit(X, y, lam=1e-6, intercept=True):
    A = np.c_[X, np.ones(len(X))] if intercept else X
    n, d = A.shape
    if n >= d:
        w = np.linalg.solve(A.T @ A + lam * np.eye(d), A.T @ y)
    else:  # dual form: minimum-norm solution as lam -> 0
        w = A.T @ np.linalg.solve(A @ A.T + lam * np.eye(n), y)
    return lambda Q: (np.c_[Q, np.ones(len(Q))] if intercept else Q) @ w


def ridge_loo(X, y, lam, intercept=True):
    """Exact leave-one-out residuals of ridge regression (hat-matrix formula)."""
    A = np.c_[X, np.ones(len(X))] if intercept else X
    n = len(A)
    K = A @ A.T
    H = K @ np.linalg.inv(K + lam * np.eye(n))
    r = y - H @ y
    d = 1 - np.diag(H)
    return r / np.where(np.abs(d) < 1e-9, 1e-9, d)


def gd_fit(X, y, steps=1, lr=None, intercept=True):
    """K steps of gradient descent on squared loss from w = 0: what K linear self-attention layers compute in
    von Oswald et al.'s construction. One step gives w = lr * X^T y / n, a linear-kernel weighted sum of the
    example outputs."""
    A = np.c_[X, np.ones(len(X))] if intercept else X
    n = len(A)
    if lr is None:
        L = np.linalg.eigvalsh(A.T @ A / n).max()
        lr = 1.0 / max(L, 1e-9)
    w = np.zeros(A.shape[1])
    for _ in range(steps):
        w -= lr * A.T @ (A @ w - y) / n
    return lambda Q: (np.c_[Q, np.ones(len(Q))] if intercept else Q) @ w


def knn_fit(X, y, k=1):
    def pred(Q):
        D = ((Q[:, None, :] - X[None]) ** 2).sum(-1)
        idx = np.argsort(D, axis=1)[:, :k]
        return y[idx].mean(1)
    return pred


def kernel_fit(X, y, bw=None):
    """Softmax attention over the examples (Nadaraya-Watson): what one softmax head over (x_i, y_i) pairs does."""
    if bw is None:
        D = ((X[:, None] - X[None]) ** 2).sum(-1)
        bw = np.median(D[D > 0]) if (D > 0).any() else 1.0

    def pred(Q):
        D = ((Q[:, None, :] - X[None]) ** 2).sum(-1)
        Wt = np.exp(-(D - D.min(1, keepdims=True)) / bw)
        return (Wt * y).sum(1) / Wt.sum(1)
    return pred


def poly_features(X, deg):
    cols = [X]
    d = X.shape[1]
    if deg >= 2:
        cols.append(np.stack([X[:, i] * X[:, j] for i in range(d) for j in range(i, d)], 1))
    if deg >= 3:
        cols.append(np.stack([X[:, i] * X[:, j] * X[:, k] for i in range(d) for j in range(i, d) for k in range(j, d)], 1))
    return np.concatenate(cols, 1)


def poly_fit(X, y, deg=2, lam=1e-6):
    d = X.shape[1]
    if (deg == 2 and d > 10) or (deg == 3 and d > 4):
        return None
    f = ridge_fit(poly_features(X, deg), y, lam)
    return lambda Q: f(poly_features(Q, deg))


def omp_fit(X, y, max_k=4, tol=1e-8):
    """Orthogonal matching pursuit: greedy sparse least squares (what Lasso does for Garg's sparse class)."""
    n, d = X.shape
    S = []
    r = y - y.mean()
    for _ in range(min(max_k, n - 2, d)):
        c = np.abs(X.T @ r) / (np.linalg.norm(X, axis=0) + 1e-12)
        c[S] = -1
        S.append(int(np.argmax(c)))
        A = np.c_[X[:, S], np.ones(n)]
        w, *_ = np.linalg.lstsq(A, y, rcond=None)
        r = y - A @ w
        if (r ** 2).mean() < tol * (y.var() + 1e-12):
            break
    A = np.c_[X[:, S], np.ones(n)]
    w, *_ = np.linalg.lstsq(A, y, rcond=None)
    return lambda Q: np.c_[Q[:, S], np.ones(len(Q))] @ w


def relu_basis_fit(X, y, lam=1e-6):
    """1-d piecewise-linear regression with hinges at the example inputs (a kernel on deep features)."""
    if X.shape[1] != 1:
        return None
    knots = np.sort(X[:, 0])

    def feats(Q):
        return np.c_[Q, np.maximum(0, Q[:, :1] - knots[None, :])]
    f = ridge_fit(feats(X), y, lam=1e-3)
    return lambda Q: f(feats(Q))


def tree_fit(X, y, depth=3, min_leaf=1, classify=False):
    """Greedy regression/classification tree (CART-style) on the examples."""
    def build(idx, dep):
        yy = y[idx]
        leaf = (np.bincount(yy.astype(int)).argmax() if classify else yy.mean())
        if dep == 0 or len(idx) <= min_leaf or np.all(yy == yy[0]):
            return leaf
        best = None
        for j in range(X.shape[1]):
            o = idx[np.argsort(X[idx, j], kind="stable")]
            xs, ys = X[o, j], y[o]
            cs, cs2 = np.cumsum(ys), np.cumsum(ys ** 2)
            tot, tot2, m = cs[-1], cs2[-1], len(o)
            nl = np.arange(1, m)
            sl, sl2 = cs[:-1], cs2[:-1]
            cost = (sl2 - sl ** 2 / nl) + ((tot2 - sl2) - (tot - sl) ** 2 / (m - nl))
            ok = (xs[1:] > xs[:-1]) & (nl >= min_leaf) & (m - nl >= min_leaf)
            if not ok.any():
                continue
            cost = np.where(ok, cost, np.inf)
            b = int(np.argmin(cost))
            if best is None or cost[b] < best[0] - 1e-12:
                t = (xs[b] + xs[b + 1]) / 2
                best = (cost[b], j, t, idx[X[idx, j] <= t], idx[X[idx, j] > t])
        if best is None:
            return leaf
        _, j, t, L, R = best
        return (j, t, build(L, dep - 1), build(R, dep - 1))

    root = build(np.arange(len(y)), depth)

    def one(q, node):
        while isinstance(node, tuple):
            j, t, l, r = node
            node = l if q[j] <= t else r
        return node
    return lambda Q: np.array([one(q, root) for q in Q], float)


# ---------------------------------------------------------------- boolean concept learners (x in {0,1}^d, y in {0,1})
def conj_fit(X, y):
    """Valiant's elimination: keep the literals true in every positive example."""
    P = X[y == 1]
    if len(P) == 0:
        return lambda Q: np.zeros(len(Q))
    pos = np.all(P == 1, 0); neg = np.all(P == 0, 0)
    return lambda Q: (np.all(Q[:, pos] == 1, 1) & np.all(Q[:, neg] == 0, 1)).astype(float)


def disj_fit(X, y):
    f = conj_fit(1 - X, 1 - y)
    return lambda Q: 1 - f(1 - Q)


def parity_fit(X, y):
    """Solve y = a.x + c over GF(2) by Gaussian elimination: least squares in the field of two elements."""
    A = np.c_[X.astype(np.uint8), np.ones(len(X), np.uint8), y.astype(np.uint8)]
    n, m = A.shape
    nv = m - 1
    row, piv = 0, []
    for col in range(nv):
        r = next((i for i in range(row, n) if A[i, col]), None)
        if r is None:
            continue
        A[[row, r]] = A[[r, row]]
        for i in range(n):
            if i != row and A[i, col]:
                A[i] ^= A[row]
        piv.append(col); row += 1
        if row == n:
            break
    if any(A[i, :nv].sum() == 0 and A[i, nv] for i in range(n)):
        return None  # inconsistent: not a parity
    sol = np.zeros(nv, np.uint8)
    for i, col in enumerate(piv):
        sol[col] = A[i, nv]
    a, c = sol[:-1], sol[-1]
    return lambda Q: ((Q.astype(np.uint8) @ a + c) % 2).astype(float)


def declist_fit(X, y, max_len=6):
    """Rivest's greedy decision list over single literals: repeatedly find a literal whose covered examples
    all share one label."""
    idx = np.arange(len(y))
    rules = []
    for _ in range(max_len):
        if len(idx) == 0:
            break
        if np.all(y[idx] == y[idx[0]]):
            rules.append((None, None, y[idx[0]]))
            idx = idx[:0]
            break
        best = None
        for j in range(X.shape[1]):
            for v in (0, 1):
                cov = idx[X[idx, j] == v]
                if len(cov) and np.all(y[cov] == y[cov[0]]):
                    if best is None or len(cov) > len(best[3]):
                        best = (j, v, y[cov[0]], cov)
        if best is None:
            return None
        j, v, lab, cov = best
        rules.append((j, v, lab))
        idx = np.setdiff1d(idx, cov)
    default = rules[-1][2] if rules and rules[-1][0] is None else (np.bincount(y.astype(int)).argmax() if len(y) else 0)

    def pred(Q):
        out = np.full(len(Q), float(default))
        done = np.zeros(len(Q), bool)
        for j, v, lab in rules:
            if j is None:
                break
            m = (~done) & (Q[:, j] == v)
            out[m] = lab; done |= m
        return out
    return pred


def threshold_fit(X, y):
    """Linear threshold unit: least squares on +-1 labels, then sign (a perceptron-like separator)."""
    f = ridge_fit(X, 2 * y - 1, lam=1e-3)
    return lambda Q: (f(Q) > 0).astype(float)


# ---------------------------------------------------------------- selection by leave-one-out
REG_LEARNERS = {
    "mean": (mean_fit, 0), "1nn": (lambda X, y: knn_fit(X, y, 1), 1), "3nn": (lambda X, y: knn_fit(X, y, 3), 1),
    "softmax_attn": (kernel_fit, 1),
    "gd1": (lambda X, y: gd_fit(X, y, 1), 1), "gd3": (lambda X, y: gd_fit(X, y, 3), 1), "gd10": (lambda X, y: gd_fit(X, y, 10), 1),
    "ols": (lambda X, y: ridge_fit(X, y, 1e-8), 2), "ridge": (lambda X, y: ridge_fit(X, y, 1.0), 2),
    "omp": (omp_fit, 2), "poly2": (lambda X, y: poly_fit(X, y, 2), 3), "poly3": (lambda X, y: poly_fit(X, y, 3), 4),
    "relu1d": (relu_basis_fit, 3), "tree": (lambda X, y: tree_fit(X, y, 3), 3),
}
BOOL_LEARNERS = {
    "majority": (lambda X, y: (lambda Q: np.full(len(Q), float(y.mean() >= 0.5))), 0),
    "1nn": (lambda X, y: knn_fit(X, y, 1), 1), "conj": (conj_fit, 1), "disj": (disj_fit, 1), "parity": (parity_fit, 2),
    "declist": (declist_fit, 2), "threshold": (threshold_fit, 2), "tree": (lambda X, y: tree_fit(X, y, 3, classify=True), 3),
}


def loo_errors(fit, X, y, classify=False):
    n = len(y)
    errs = []
    for i in range(n):
        m = np.ones(n, bool); m[i] = False
        try:
            f = fit(X[m], y[m])
            p = None if f is None else float(f(X[i:i + 1])[0])
        except Exception:
            p = None
        if p is None or not np.isfinite(p):
            errs.append(np.inf if not classify else 1.0)
        else:
            errs.append(float(p != y[i]) if classify else (p - y[i]) ** 2)
    return np.array(errs)


def select(X, y, learners, classify=False, use_loo=True, complexity=0.0):
    """Return (name, predictor, score, table). Score is LOO error (MSE or error rate), lower is better.
    With use_loo=False the score is the training error (which always favours the most flexible learner)."""
    table = []
    for name, (fit, cplx) in learners.items():
        try:
            f = fit(X, y)
        except Exception:
            f = None
        if f is None:
            continue
        if use_loo:
            e = loo_errors(fit, X, y, classify)
            e = np.where(np.isfinite(e), e, 1e9)
            s = float(e.mean())
        else:
            try:
                p = f(X)
                s = float(np.mean(p != y) if classify else np.mean((p - y) ** 2))
            except Exception:
                continue
        table.append((s + complexity * cplx, cplx, name, f))
    table.sort(key=lambda t: (t[0], t[1]))
    if not table:
        return None
    s, _, name, f = table[0]
    return name, f, s, [(t[2], round(t[0], 4)) for t in table]
