"""One entry point for the code-only in-context learner.

    from icl.api import solve, predict_next, fit_grid, induction_copier

    solve([("hot", "cold"), ("big", "small")], "fast")        -> Result(answer='slow', confidence=..., method='rel:antonym')
    solve([((1, 2), 5), ((2, 0), 4), ((0, 1), 2)], (3, 3))    -> numeric fit chosen by leave-one-out
    predict_next([2, 5, 11, 23, 47])                          -> Result(95, via=linrec1c)
    fit_grid(train_pairs)                                      -> (predictor, info with leave-one-pair-out)
    induction_copier()(tokens)                                -> (next token, match score, attention mass) or None

Every answer carries a confidence from leave-one-out on the examples; .refused is True below the threshold.
Thresholds were tuned on the TUNE task families of the dev benchmarks (RESULTS.md).
"""
import numpy as np
from .core import Solver, Result
from . import sequences as _seq
from . import grids as _grids
from . import numeric as _num

_WORD_SOLVER = None
# thresholds tuned on the TUNE families (RESULTS.md, words benchmark): recognised answers are reliable,
# learned ones need leave-one-out support
T_RECOGNIZE = 0.0
T_LEARN = 0.57


def word_solver(list_subset=None):
    global _WORD_SOLVER
    if _WORD_SOLVER is None:
        from . import words as W
        L = W.WordOps(lists=True, weights=True, strings=True, compose=True, list_subset=list_subset).learners() + W.word_learners()
        _WORD_SOLVER = Solver(L, threshold=0.0)
    return _WORD_SOLVER


def _is_num_vec(x):
    try:
        np.asarray(x, dtype=float)
        return True
    except (TypeError, ValueError):
        return False


def solve(examples, query):
    """Dispatch on the value types of the examples."""
    xs = [x for x, _ in examples]
    ys = [y for _, y in examples]
    if all(isinstance(x, str) for x in xs):
        r = word_solver().solve(list(examples), query)
        t = T_LEARN if r.kind == "learn" else T_RECOGNIZE
        r.refused = r.answer is None or r.confidence < t
        return r
    if all(_is_num_vec(x) for x in xs) and all(_is_num_vec(y) and np.ndim(y) == 0 for y in ys):
        X = np.atleast_2d(np.asarray(xs, dtype=float))
        if X.shape[0] != len(xs):
            X = X.T
        y = np.asarray(ys, dtype=float)
        is_bool = set(np.unique(y)) <= {0.0, 1.0} and set(np.unique(X)) <= {0.0, 1.0}
        learners = _num.BOOL_LEARNERS if is_bool else _num.REG_LEARNERS
        s = _num.select(X, y, learners, classify=is_bool, complexity=0.0)
        if s is None:
            return Result(refused=True)
        name, f, score, table = s
        q = np.atleast_2d(np.asarray(query, dtype=float))
        ans = float(f(q)[0])
        if is_bool:
            conf = 1 - score
        else:
            conf = float(max(0.0, 1 - score / (np.var(y) + 1e-12)))
        return Result(answer=ans, confidence=conf, method=name, kind="learn", refused=conf < 0.5, ranking=table[:5])
    return Result(refused=True)


def predict_next(seq, search=True, threshold=0.6):
    return _seq.predict_next(seq, _seq.default_predictors(search=search), threshold=threshold)


def fit_grid(train_pairs):
    return _grids.fit_cellwise(train_pairs)


def induction_copier(space="q08", min_cos=0.35):
    from .induction import FuzzyInduction
    from . import words as W
    V = W.vectors()
    return FuzzyInduction(vec=lambda w: V.vec(space, w), min_cos=min_cos).predict
