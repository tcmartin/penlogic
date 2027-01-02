"""Compare fixed, mutation-trained linear and tiny learned nonlinear rule selectors."""

import random, sys, json, math
from pathlib import Path
import numpy as np
from meta_icl import views


def episode(r, kind):
    n = r.choice([2, 3, 4])
    classes = [c for c in range(3) for _ in range(n)]
    goal = r.randrange(3)
    d = r.randrange(3, 7)
    p = r.randrange(d)

    def word(length):
        return "".join(r.choices("abcdefghijk", k=length))

    patterns = [word(r.randint(2, 4)) for _ in range(3)]
    centers = [[r.gauss(0, 1) for _ in range(d)] for _ in range(3)]
    scales = [10 ** r.uniform(-2, 2) for _ in range(d)]

    def sample(c):
        if kind == 0:
            return patterns[c] + word(r.randrange(3, 9))
        if kind == 1:
            return word(r.randrange(4, 8)) + patterns[c]
        if kind == 2:
            return word(4 + c * 2)
        if kind == 3:
            row = [word(3) for _ in range(d)]
            row[p] = patterns[c]
            return " ".join(row)
        if kind == 4:
            row = [r.randint(0, 9) for _ in range(d)]
            row[p] = c * 4 + r.random()
            return row
        if kind == 5:
            return [
                scales[i] * (v + r.gauss(0, 0.55)) for i, v in enumerate(centers[c])
            ]
        if kind == 6:
            return [v + r.gauss(0, 0.85) for v in centers[c]]
        if kind == 7:
            g = 10 ** r.uniform(-1, 1)
            return [g * (v + r.gauss(0, 0.38)) for v in centers[c]]
        if kind == 8:
            a = list(range(d))
            r.shuffle(a)
            a[p] = c + 10
            return a
        return [r.choice([0, 1, 2]) if i != p else c for i in range(d)]

    return [sample(c) for c in classes + [goal]], classes, goal


def batch(seed, n):
    rng = random.Random(seed)
    X = np.zeros((n, 48, 10))
    V = np.zeros((n, 48, 3))
    M = np.full((n, 48), -1000.0)
    Y = []
    for i in range(n):
        rows, y, t = episode(rng, i % 10)
        for j, (_, f, v) in enumerate(views(rows, y, 3)):
            X[i, j] = f
            V[i, j] = v
            M[i, j] = 0
        Y.append(t)
    return X, V, M, np.array(Y)


def soft(z):
    p = np.exp(z - z.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def forward(z, V, M):
    a = soft(z + M)
    return a, (a[:, :, None] * V).sum(1)


def main(dest):
    X, V, M, y = batch(1337, 1400)
    tx, tv, tm, ty = batch(4092, 400)
    rng = np.random.default_rng(3486)

    def objective(w):
        a, p = forward(X @ w, V, M)
        return np.mean(soft(p * 2)[np.arange(len(y)), y])

    w = np.zeros(10)
    fixed = w.copy()
    fixed[0] = 8
    for scale in [3.0, 1.0, 0.25, 0.05]:
        for step in range(50):
            new = np.clip(w + scale * rng.normal(size=10), -12, 12)
            if objective(new) > objective(w):
                w = new
    print("linear", w, flush=True)
    W = rng.normal(0, 0.4, (10, 8))
    b = np.zeros(8)
    o = rng.normal(0, 0.3, 8)
    # Small CPU comparison only. Optimize query loss through soft voting weights.
    params = [W, b, o]
    m = [np.zeros_like(x) for x in params]
    v = [np.zeros_like(x) for x in params]
    for step in range(1, 401):
        idx = rng.integers(len(y), size=48)
        x = X[idx]
        values = V[idx]
        h = np.tanh(x @ W + b)
        a, p = forward(h @ o, values, M[idx])
        dp = 2 * (soft(p * 2) - np.eye(3)[y[idx]]) / len(idx)
        dz = a * ((values - p[:, None, :]) * dp[:, None, :]).sum(2)
        dh = (dz[:, :, None] * o) * (1 - h * h)
        grads = [
            x.reshape(-1, 10).T @ dh.reshape(-1, 8),
            dh.sum((0, 1)),
            (h * dz[:, :, None]).sum((0, 1)),
        ]
        for j, (par, g) in enumerate(zip(params, grads)):
            m[j] = 0.9 * m[j] + 0.1 * g
            v[j] = 0.999 * v[j] + 0.001 * g * g
            par -= 0.02 * m[j] / (np.sqrt(v[j]) + 1e-8)
    models = dict(
        equal=dict(linear=[0.0] * 10),
        fixed=dict(linear=fixed.tolist()),
        linear=dict(linear=w.tolist()),
        neural=dict(hidden=W.T.tolist(), bias=b.tolist(), out=o.tolist()),
    )
    for name, z in zip(
        models, [tx @ np.zeros(10), tx @ fixed, tx @ w, np.tanh(tx @ W + b) @ o]
    ):
        a, p = forward(z, tv, tm)
        print(name, "validation", int((p.argmax(1) == ty).sum()), len(ty), flush=True)
    dest.write_text(json.dumps(models))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
