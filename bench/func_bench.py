"""In-context function learning benchmark (Garg et al. 2022 style), with whole families held out.

For each task: draw a function from a family, k example inputs, one query. The learner sees (X, y) and must
predict f(x_q). Regression is scored by squared error divided by the family's output variance (so always
predicting the mean scores about 1.0); boolean tasks by accuracy.

  python -m bench.func_bench [n_tasks_per_cell]
"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from icl import numeric as N

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fam_linear(rng, d=5, noise=0.0):
    w = rng.normal(size=d)
    return d, lambda X: X @ w + noise * rng.normal(size=len(X))


def fam_sparse(rng, d=10, s=2):
    w = np.zeros(d); w[rng.choice(d, s, replace=False)] = rng.normal(size=s) * 2
    return d, lambda X: X @ w


def fam_quad(rng, d=2):
    A = rng.normal(size=(d, d)); b = rng.normal(size=d)
    return d, lambda X: np.einsum("ni,ij,nj->n", X, A, X) + X @ b


def fam_cubic1(rng):
    c = rng.normal(size=4)
    return 1, lambda X: c[0] + c[1] * X[:, 0] + c[2] * X[:, 0] ** 2 + c[3] * X[:, 0] ** 3


def fam_relu1(rng):
    t = rng.normal(); a, b = rng.normal(size=2) * 2
    return 1, lambda X: a * np.maximum(0, X[:, 0] - t) + b * X[:, 0]


def fam_product(rng, d=3):
    i, j = rng.choice(d, 2, replace=False); a = rng.normal() * 2
    return d, lambda X: a * X[:, i] * X[:, j]


def fam_tree_reg(rng, d=4):
    j1, j2 = rng.choice(d, 2, replace=False); t1, t2 = rng.normal(size=2) * 0.5; v = rng.normal(size=3) * 2
    return d, lambda X: np.where(X[:, j1] <= t1, v[0], np.where(X[:, j2] <= t2, v[1], v[2]))


def fam_sparse20(rng):
    return fam_sparse(rng, 20, 3)


def fam_tree20(rng):
    """Garg et al.'s decision trees: depth 4 over signs of coordinates of a 20-dim input, N(0,1) leaves."""
    d, depth = 20, 4
    feats = rng.integers(0, d, 2 ** depth - 1); leaves = rng.normal(size=2 ** depth)

    def f(X):
        node = np.zeros(len(X), int)
        for _ in range(depth):
            go = X[np.arange(len(X)), feats[node]] > 0
            node = 2 * node + 1 + go
        return leaves[node - (2 ** depth - 1)]
    return d, f


def fam_sine1(rng):
    a, f, p = rng.normal() * 2, rng.uniform(0.5, 1.5), rng.uniform(0, 6.3)
    return 1, lambda X: a * np.sin(f * X[:, 0] + p)


# boolean families: x in {0,1}^d
def b_conj(rng, d=8):
    S = rng.choice(d, rng.integers(2, 4), replace=False); neg = rng.random(len(S)) < 0.3
    return d, lambda X: np.all(np.where(neg, X[:, S] == 0, X[:, S] == 1), 1).astype(float)


def b_disj(rng, d=8):
    S = rng.choice(d, rng.integers(2, 4), replace=False)
    return d, lambda X: np.any(X[:, S] == 1, 1).astype(float)


def b_parity(rng, d=6, k=2):
    S = rng.choice(d, k, replace=False)
    return d, lambda X: (X[:, S].sum(1) % 2).astype(float)


def b_majority(rng, d=7):
    S = rng.choice(d, 3, replace=False)
    return d, lambda X: (X[:, S].sum(1) >= 2).astype(float)


def b_declist(rng, d=8):
    S = rng.choice(d, 3, replace=False); v = rng.integers(0, 2, 3); lab = rng.integers(0, 2, 4)

    def f(X):
        out = np.full(len(X), float(lab[3]))
        done = np.zeros(len(X), bool)
        for k in range(3):
            m = (~done) & (X[:, S[k]] == v[k]); out[m] = lab[k]; done |= m
        return out
    return d, f


def b_threshold(rng, d=8):
    w = rng.normal(size=d); t = w.sum() / 2
    return d, lambda X: (X @ w > t).astype(float)


def b_tree(rng, d=6):
    j1, j2, j3 = rng.choice(d, 3, replace=False); lab = rng.integers(0, 2, 4)
    return d, lambda X: np.where(X[:, j1] == 0, np.where(X[:, j2] == 0, lab[0], lab[1]), np.where(X[:, j3] == 0, lab[2], lab[3])).astype(float)


REG = {"tune": {"linear5": fam_linear, "sparse10": fam_sparse, "quad2": fam_quad, "tree4": fam_tree_reg},
       "held": {"linear8_noisy": lambda r: fam_linear(r, 8, 0.3), "cubic1": fam_cubic1, "relu1": fam_relu1,
                "product3": fam_product, "sine1": fam_sine1, "linear20": lambda r: fam_linear(r, 20),
                "sparse20_3": fam_sparse20, "tree20_d4": fam_tree20}}
BOOL = {"tune": {"conj8": b_conj, "parity6_2": b_parity, "tree6": b_tree},
        "held": {"disj8": b_disj, "parity8_3": lambda r: b_parity(r, 8, 3), "majority7": b_majority, "declist8": b_declist,
                 "threshold8": b_threshold}}


def family_var(fam, seed=123):
    rng = np.random.default_rng(seed)
    ys = []
    for _ in range(300):
        d, f = fam(rng)
        ys.append(f(rng.normal(size=(20, d))))
    return float(np.var(np.concatenate(ys)))


def run(n=100, shots=(5, 10, 20, 40), seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    t0 = time.time()
    for kind, fams in (("reg", REG), ("bool", BOOL)):
        learners = N.REG_LEARNERS if kind == "reg" else N.BOOL_LEARNERS
        for split, group in fams.items():
            for fname, fam in group.items():
                var = family_var(fam) if kind == "reg" else 1.0
                for k in shots:
                    for _ in range(n):
                        d, f = fam(rng)
                        if kind == "reg":
                            X = rng.normal(size=(k + 1, d))
                        else:
                            X = rng.integers(0, 2, size=(k + 1, d)).astype(float)
                        y = f(X)
                        Xe, ye, xq, yq = X[:k], y[:k], X[k:], y[k]
                        row = {"kind": kind, "split": split, "family": fname, "shots": k, "var_ex": float(np.var(ye)) + 1e-9, "L": {}}
                        # every learner: query error, leave-one-out score and training score, so selection rules
                        # (with or without LOO, any complexity prior) can be evaluated offline
                        for name, (fit, cplx) in learners.items():
                            try:
                                g = fit(Xe, ye)
                                p = float(g(xq)[0]) if g is not None else None
                            except Exception:
                                g, p = None, None
                            if g is None or p is None or not np.isfinite(p):
                                continue
                            qerr = (p - yq) ** 2 / var if kind == "reg" else float(p != yq)
                            e = N.loo_errors(fit, Xe, ye, classify=(kind == "bool"))
                            e = np.where(np.isfinite(e), e, 1e9)
                            try:
                                tr = g(Xe)
                                trs = float(np.mean(tr != ye) if kind == "bool" else np.mean((tr - ye) ** 2))
                            except Exception:
                                trs = 1e9
                            row["L"][name] = [qerr, float(e.mean()), trs, cplx]
                        rows.append(row)
                print(f"{kind} {split} {fname} done {time.time() - t0:.0f}s", flush=True)
    out = os.path.join(ROOT, "results", "func_rows.jsonl")
    with open(out, "w") as fo:
        for r in rows:
            fo.write(json.dumps(r) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 100)
