"""In-context fitting with the code-only ICL library (../nonneural-icl, used read-only).

For tasks whose examples are all numbers in and a number out, and that have at
least three examples (mostly HumanEval), the library fits a numeric learner
(ridge, polynomial, trees, nearest neighbour ...) to the examples and picks it
by leave-one-out. If it is confident, its predictions on the generated inputs
act as a second, independent opinion: a candidate program that agrees with
them gets the feature `icl_agree`. Needs numpy (project venv); without it, or
without the library, nothing happens.
"""
import os
import sys

ICL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "nonneural-icl")
_API = None
STATS = {"tasks": 0, "confident": 0}


def _api():
    global _API
    if _API is None:
        try:
            # one BLAS thread: the solver workers run under an address-space limit, and
            # OpenBLAS otherwise reserves buffers for every core at import
            for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
                os.environ.setdefault(v, "1")
            if ICL_DIR not in sys.path:
                sys.path.insert(0, ICL_DIR)
            import numpy  # noqa: F401
            from icl import numeric
            _API = numeric
        except BaseException:
            _API = False
    return _API


def _num(v):
    return type(v) in (int, float)


def applicable(task):
    return len(task.examples) >= 3 and all(
        all(_num(a) for a in e.args) and _num(e.out) for e in task.examples)


def predictions(task, inputs, min_conf=0.99):
    """Predicted outputs for inputs (list of arg tuples), or None if not confident."""
    num = _api()
    if not num or not applicable(task):
        return None
    import numpy as np
    STATS["tasks"] += 1
    X = np.asarray([[float(a) for a in e.args] for e in task.examples])
    y = np.asarray([float(e.out) for e in task.examples])
    try:
        s = num.select(X, y, num.REG_LEARNERS, classify=False, complexity=0.0)
    except Exception:
        return None
    if s is None:
        return None
    name, f, score, _ = s
    conf = float(max(0.0, 1 - score / (np.var(y) + 1e-12)))
    if conf < min_conf:
        return None
    rows = [a for a in inputs if len(a) == X.shape[1] and all(_num(v) for v in a)]
    if not rows:
        return None
    STATS["confident"] += 1
    Q = np.asarray([[float(v) for v in a] for a in rows])
    try:
        pred = f(Q)
    except Exception:
        return None
    out = {}
    for a, p in zip(rows, pred):
        out[repr(tuple(a))] = float(p)
    return out, name, conf
