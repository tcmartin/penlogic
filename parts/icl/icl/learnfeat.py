"""Round 7: learned feature maps for in-context ridge fitting on grids (Trevor's hypothesis, second test).

Round 6 showed that ridge on fixed hand-built cell features learns few tasks in context. Here the features are
learned across many tasks, as a network's are in pretraining:
  - candidate features: for every shape-preserving operation o in the pools (our grid ops, numpy- and
    scipy-mined ops, the ARC agent's transforms), the one-hot colour of o(input) at each cell (10 per op);
  - selection across tasks ("pretraining"): on thousands of same-shape training tasks (RE-ARC, BARC leak-free,
    leak-filtered against the sealed ARC hashes), score each op by how much more of the output its o(input)
    explains than the input itself does, and keep the K most useful ops;
  - in context: ridge from [base cell features + selected op one-hots] to the one-hot output colour.
The fitted map is exportable: feature ids, weights, X^T X and X^T y (see fit_grid_learned / RepMap).
"""
import json, os, hashlib, random
import numpy as np
from .compose import freeze

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEL = os.path.join(ROOT, "data", "learned_feats.json")
SEALED = "/home/trevor/Projects/Research/penlogic/arc-sealed-input-hashes.txt"
REARC = "/srv/ai/datasets/arc/re-arc-src/re_arc_tasks/re_arc/tasks"
BARC = "/media/trevor/New Volume/datasets-nonneural/barc-200k-heavy/data_100k.leakfree.jsonl"


def _sealed():
    return set(open(SEALED).read().split())


def _h(g):
    return hashlib.sha256(json.dumps(g, separators=(",", ":")).encode()).hexdigest()


def training_tasks(n_rearc=2, n_barc=1500, seed=0, skip=0):
    """Same-shape tasks (3 demonstrations + 1 query) from RE-ARC and BARC, leak-filtered."""
    S = _sealed()
    rng = random.Random(seed)
    out = []
    for fn in sorted(os.listdir(REARC)):
        ex = json.load(open(os.path.join(REARC, fn)))
        ex = [e for e in ex if np.array(e["input"]).shape == np.array(e["output"]).shape and max(np.array(e["input"]).shape) <= 20]
        rng.shuffle(ex)
        for k in range(n_rearc):
            part = ex[k * 4:(k + 1) * 4]
            if len(part) == 4 and not any(_h(e["input"]) in S for e in part):
                out.append(("rearc:" + fn[:-5], [(e["input"], e["output"]) for e in part]))
    with open(BARC) as f:
        lines = 0
        for line in f:
            lines += 1
            if lines <= skip:
                continue
            if len([t for t in out if t[0].startswith("barc")]) >= n_barc:
                break
            if rng.random() > 0.05:
                continue
            d = json.loads(line)
            ex = d["examples"]
            if len(ex) < 4:
                continue
            ex = [(a, b) for a, b in ex[:4]]
            if not all(np.array(a).shape == np.array(b).shape and max(np.array(a).shape) <= 20 for a, b in ex):
                continue
            if any(_h(a) in S for a, _ in ex):
                continue
            out.append((f"barc:{lines}", ex))
    return out


def shape_ops():
    from . import gridops as GO
    from .compose import base_ops
    ops = {k: v[1] for k, v in base_ops().items() if v[0] == "grid"}
    for pool in (GO.as_ops(), GO.numpy_ops(), GO.ndimage_ops(), GO.arc_ops()):
        ops.update({k: v[1] for k, v in pool.items()})
    return ops


def op_usefulness(tasks, ops, log=None):
    """For each op: mean over tasks of (share of output cells equal to o(input)) - (share equal to the input),
    over the demonstration pairs, counted only where o keeps the shape."""
    from .compose import _guarded_call
    gain = {k: 0.0 for k in ops}
    wins = {k: 0 for k in ops}
    for t_i, (name, ex) in enumerate(tasks):
        base = np.mean([(np.array(a) == np.array(b)).mean() for a, b in ex[:3]])
        for k, fn in ops.items():
            accs = []
            for a, b in ex[:3]:
                try:
                    r = _guarded_call(fn, freeze(a))
                except BaseException:
                    r = None
                if r is None or np.array(r).shape != np.array(b).shape:
                    accs = None
                    break
                accs.append((np.array(r) == np.array(b)).mean())
            if accs:
                g = float(np.mean(accs)) - base
                gain[k] += max(0.0, g)
                wins[k] += g > 0.05
        if log and t_i % 100 == 0:
            log(t_i, len(tasks))
    n = max(1, len(tasks))
    return {k: (gain[k] / n, wins[k]) for k in ops}


def select(K=40, n_rearc=2, n_barc=1200, log=None):
    tasks = training_tasks(n_rearc, n_barc)
    ops = shape_ops()
    if log:
        log(f"{len(tasks)} training tasks, {len(ops)} candidate ops")
    U = op_usefulness(tasks, ops, log)
    ranked = sorted(U.items(), key=lambda kv: -kv[1][0])
    json.dump({k: [float(g), int(w)] for k, (g, w) in ranked}, open(SEL.replace(".json", "_all_scores.json"), "w"))
    chosen = [k for k, (g, w) in ranked[:K] if g > 0]
    json.dump({"ops": chosen, "scores": {k: [float(U[k][0]), int(U[k][1])] for k in chosen}, "n_tasks": len(tasks),
               "sources": sorted({t[0].split(":")[0] for t in tasks})}, open(SEL, "w"), indent=1)
    return chosen


# ---------------------------------------------------------------- in-context fit over learned features
class RepMap:
    """An exportable fitted map: feature ids, ridge weights W (features x 10 colours), and the sufficient
    statistics X^T X and X^T Y from which W = (X^T X + lam I)^-1 X^T Y can be recomputed or merged."""

    def __init__(self, feature_ids, W, XtX, XtY, lam, op_names):
        self.feature_ids, self.W, self.XtX, self.XtY, self.lam, self.op_names = feature_ids, W, XtX, XtY, lam, op_names

    def features(self, g):
        return cell_features(g, self.op_names)[0]

    def predict(self, g):
        g = np.asarray(g)
        P = self.features(g) @ self.W
        return freeze(P.argmax(1).reshape(g.shape))

    def export(self):
        return {"feature_ids": self.feature_ids, "weights": self.W.tolist(), "xtx": self.XtX.tolist(), "xty": self.XtY.tolist(),
                "lambda": self.lam, "ops": self.op_names}


_OPS = None


def _ops():
    global _OPS
    if _OPS is None:
        _OPS = shape_ops()
    return _OPS


def cell_features(g, op_names):
    from .repfit import grid_cell_features
    from .compose import _guarded_call
    g = np.asarray(g)
    base = grid_cell_features(g)
    ids = [f"base:{i}" for i in range(base.shape[1])]
    blocks = [base]
    ops = _ops()
    for k in op_names:
        try:
            r = _guarded_call(ops[k], freeze(g)) if k in ops else None
        except BaseException:
            r = None
        oh = np.zeros((g.size, 10))
        if r is not None and np.array(r).shape == g.shape:
            v = np.clip(np.array(r).ravel(), 0, 9)
            oh[np.arange(g.size), v] = 1
        blocks.append(oh)
        ids += [f"{k}=={c}" for c in range(10)]
    return np.hstack(blocks), ids


def selected_ops():
    return json.load(open(SEL))["ops"] if os.path.exists(SEL) else []


def fit_grid_learned(ex, lam=1.0, op_names=None):
    op_names = selected_ops() if op_names is None else op_names
    Xs, Ys, ids = [], [], None
    for x, y in ex:
        X, ids = cell_features(x, op_names)
        yv = np.asarray(y).ravel()
        Y = np.zeros((len(yv), 10)); Y[np.arange(len(yv)), np.clip(yv, 0, 9)] = 1
        Xs.append(X); Ys.append(Y)
    X, Y = np.vstack(Xs), np.vstack(Ys)
    XtX, XtY = X.T @ X, X.T @ Y
    W = np.linalg.solve(XtX + lam * np.eye(X.shape[1]), XtY)
    ev = np.linalg.eigvalsh(XtX)
    dof = float(np.sum(ev / (ev + lam)))
    return RepMap(ids, W, XtX, XtY, lam, op_names), dof
