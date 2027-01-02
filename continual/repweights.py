"""In-context ridge fits that become permanent weights (round 2; Trevor's "ICL into weights").

icl-freeze-5's representation route fits a ridge map on fixed feature maps for every request (grid cells, list
elements, numbers, lists -> int) and throws it away. Here every stored episode's examples are turned into the
same features, and episodes whose examples one shared map explains are pooled into a *cluster* that keeps only
sufficient statistics: A = sum XᵀX, B = sum XᵀY. A cluster is a permanent weight matrix W = (A + lam I)^-1 B,
learned from all its episodes' examples (typically 6 episodes x 3-5 examples instead of one episode's 3-5), and
updating it is exact: adding an episode adds its XᵀX and XᵀY, in any order.

At wake, each validated cluster is an icl fitter: it adds the request's own examples to the cluster statistics
(in-context learning on top of the consolidated weights) and answers if the combined map reproduces every example.
A cluster is validated only if leave-one-episode-out holds: the map from the other episodes reproduces each held-
out episode's examples exactly. Clusters never merge across feature routes.
"""
import numpy as np

from .engine import freeze

LAM = {"grid": 1.0, "list": 1e-3, "int": 1e-3, "list_int": 1e-3}


def _rf():
    from icl import repfit as R
    return R


def episode_xy(route, ex):
    R = _rf()
    if route == "grid":
        Xs, Ys = [], []
        for x, y in ex:
            X = R.grid_cell_features(x)
            yv = np.asarray(y).ravel()
            Y = np.zeros((len(yv), 10)); Y[np.arange(len(yv)), np.clip(yv, 0, 9)] = 1
            Xs.append(X); Ys.append(Y)
        return np.vstack(Xs), np.vstack(Ys)
    if route == "list":
        X = np.vstack([R.list_elem_features(x) for x, _ in ex]); Y = np.concatenate([np.array(y, float) for _, y in ex])
        return X, Y[:, None]
    feat = R.int_features if route == "int" else R.list_features
    X = np.vstack([feat(x) for x, _ in ex]); Y = np.array([float(y) for _, y in ex])
    return X, Y[:, None]


def decode(route, W, q):
    R = _rf()
    if route == "grid":
        q = np.asarray(q)
        return freeze((R.grid_cell_features(q) @ W).argmax(1).reshape(q.shape))
    if route == "list":
        v = R.list_elem_features(q) @ W[:, 0]
        r = np.round(v)
        return None if np.abs(v - r).max() > 0.25 else tuple(int(t) for t in r)
    feat = R.int_features if route == "int" else R.list_features
    v = float(feat(q) @ W[:, 0])
    return int(round(v)) if abs(v - round(v)) < 0.25 else None


def solve_w(route, A, B):
    return np.linalg.solve(A + LAM[route] * np.eye(len(A)), B)


def explains(route, W, ex):
    try:
        return all(decode(route, W, x) == freeze(y) for x, y in ex)
    except Exception:
        return False


class RepMemory:
    """Clusters of episodes sharing one ridge map, as sufficient statistics."""

    def __init__(self):
        self.clusters = []   # dicts: route, A, B, episodes (list of example lists), n

    def add_episode(self, ex):
        ex = [(freeze(x), freeze(y)) for x, y in ex]
        R = _rf()
        route = R.route(ex)
        if route is None or len(ex) < 2:
            return None
        try:
            X, Y = episode_xy(route, ex)
        except Exception:
            return None
        for c in self.clusters:
            if c["route"] != route or c["A"].shape[0] != X.shape[1] or c["B"].shape[1] != Y.shape[1]:
                continue
            A, B = c["A"] + X.T @ X, c["B"] + X.T @ Y
            W = solve_w(route, A, B)
            if explains(route, W, ex) and all(explains(route, W, e) for e in c["episodes"]):
                c["A"], c["B"] = A, B
                c["episodes"].append(ex)
                c["n"] += len(ex)
                return c
        c = {"route": route, "A": X.T @ X, "B": X.T @ Y, "episodes": [ex], "n": len(ex)}
        self.clusters.append(c)
        return c

    def validated(self, min_episodes=2):
        """Clusters where leave-one-episode-out holds (the others' map explains each held-out episode)."""
        out = []
        for c in self.clusters:
            if len(c["episodes"]) < min_episodes:
                continue
            ok = True
            for i, e in enumerate(c["episodes"]):
                X, Y = episode_xy(c["route"], e)
                W = solve_w(c["route"], c["A"] - X.T @ X, c["B"] - X.T @ Y)
                if not explains(c["route"], W, e):
                    ok = False
                    break
            if ok:
                out.append(c)
        return out

    def fitter(self, c):
        """icl fitter: the cluster's statistics plus the request's own examples."""
        route, A0, B0 = c["route"], c["A"], c["B"]

        def fit(xs, ys):
            ex = [(freeze(x), freeze(y)) for x, y in zip(xs, ys)]
            R = _rf()
            if R.route(ex) != route:
                return None
            try:
                X, Y = episode_xy(route, ex)
            except Exception:
                return None
            if X.shape[1] != A0.shape[0]:
                return None
            W = solve_w(route, A0 + X.T @ X, B0 + X.T @ Y)
            if not explains(route, W, ex):
                return None
            return lambda q: decode(route, W, freeze(q))
        return fit
