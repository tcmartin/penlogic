"""A learned prior over candidate programs, for recognition at small k (round 2).

Leave-one-out alone is weak with 3-5 examples (a wrong program that fits 3 examples scores like a right one).
This ranker learns, across many generated task families, which candidates tend to be right, from:
  - the candidate's leave-one-out record (hits, trials) and description length (cost, depth),
  - its kind (recognised op, composition, fitted step, ...),
  - a prior for each operation and fitter: how often candidates using it were right in training families,
  - agreement: how many other candidates (different programs) give the same answer.
It is a logistic regression fitted with plain gradient descent; its output is used both to rank candidates and
as the confidence (so refusals are calibrated on the training families).
"""
import json, math, os
import numpy as np

KINDS = ["identity", "recognize", "compose", "learn", "compose+learn", "learn+compose"]


def parts(prog):
    return [p.strip() for p in prog.split(" . ") if p.strip()]


class Ranker:
    def __init__(self, w=None, op_prior=None, mu=None, sd=None):
        self.w = None if w is None else np.asarray(w, float)
        self.op_prior = op_prior or {}
        self.mu = None if mu is None else np.asarray(mu, float)
        self.sd = None if sd is None else np.asarray(sd, float)

    def op_logodds(self, name):
        r, n = self.op_prior.get(name, (0, 0))
        return math.log((r + 1) / (n - r + 2))

    def x(self, f):
        ps = parts(f["program"])
        lo = [self.op_logodds(p) for p in ps] or [0.0]
        t = max(f["t"], 1)
        v = [f["loo_conf"], f["h"] / t, float(f["h"] == f["t"] and f["t"] > 0), f["t"], f["n"], f["cost"], f["depth"],
             math.log1p(f["votes"]), f["votes"] / max(f["ncands"], 1), min(lo), sum(lo) / len(lo),
             float(any(p.startswith("fit:") for p in ps)), float(f["n"] <= 3)]
        v += [float(f["kind"] == k) for k in KINDS]
        return np.array(v, float)

    def fit(self, feats, labels, l2=1e-3, steps=3000, lr=0.5):
        # op prior from the training candidates
        cnt = {}
        for f, y in zip(feats, labels):
            for p in set(parts(f["program"])):
                r, n = cnt.get(p, (0, 0))
                cnt[p] = (r + int(y), n + 1)
        self.op_prior = cnt
        X = np.stack([self.x(f) for f in feats]); y = np.asarray(labels, float)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Z = np.c_[(X - self.mu) / self.sd, np.ones(len(X))]
        w = np.zeros(Z.shape[1])
        for _ in range(steps):
            p = 1 / (1 + np.exp(-Z @ w))
            w -= lr * (Z.T @ (p - y) / len(y) + l2 * w)
        self.w = w
        return self

    def prob(self, f):
        z = np.r_[(self.x(f) - self.mu) / self.sd, 1.0] @ self.w
        return 1 / (1 + math.exp(-max(-30, min(30, z))))

    def save(self, path):
        json.dump({"w": self.w.tolist(), "mu": self.mu.tolist(), "sd": self.sd.tolist(),
                   "op_prior": {k: list(v) for k, v in self.op_prior.items()}}, open(path, "w"))

    @classmethod
    def load(cls, path):
        d = json.load(open(path))
        return cls(d["w"], {k: tuple(v) for k, v in d["op_prior"].items()}, d["mu"], d["sd"])


DEFAULT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ranker.json")
