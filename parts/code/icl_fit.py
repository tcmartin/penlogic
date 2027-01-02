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


# ---------------------------------------------------------------- round 5: compositional ICL as an oracle

_API2 = []


def _api2():
    """icl.api from a tagged export of nonneural-icl ($PLC_ICL_LIB, e.g. ../nonneural-icl-freeze4)."""
    if not _API2:
        p = os.environ.get("PLC_ICL_LIB", "")
        api = None
        if p and os.path.isdir(p):
            try:
                os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
                if p not in sys.path:
                    sys.path.insert(0, p)
                from icl import api as _a
                _a.BUDGET_S = float(os.environ.get("PLC_ICL_BUDGET", "4"))
                api = _a
            except BaseException:
                api = None
        _API2.append(api)
    return _API2[0]


STATS2 = {"tasks": 0, "confident": 0}


def oracle(task, queries, k=3):
    """The ICL library's answers (DP over known operations, fitted steps, chosen by
    leave-one-out on the examples) for up to k generated inputs of a one-argument task with
    at least two examples. {repr(query args): answer} for confident answers, or None."""
    api = _api2()
    if api is None or len(task.examples) < 2 or len(task.params) != 1:
        return None
    exs = [(e.args[0], e.out) for e in task.examples]
    STATS2["tasks"] += 1
    out = {}
    for q in queries[:k]:
        try:
            a = api.solve(exs, q[0])
        except BaseException:
            continue
        if a is not None and not a.refused:
            out[repr(tuple(q))] = a.answer
    if out:
        STATS2["confident"] += 1
    return out or None
