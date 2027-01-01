"""Stable entry points of the code-only in-context learner (API version 1.0; see API.md).

    from icl import api
    a = api.solve([("walk", "WALKED"), ("jump", "JUMPED")], "play")   # any skill; examples are (input, output)
    a.answer, a.confidence, a.refused, a.program, a.kind

    api.predict_next([2, 5, 11, 23, 47])       # sequence continuation
    api.fit_grid(train_pairs)                  # cell-wise grid rule, with leave-one-pair-out
    api.induction_copier()(tokens)             # fuzzy induction copy over a token list

Values: str, int, float, list/tuple of scalars, grid (list of lists of ints). Every answer carries a confidence
from leave-one-out on the examples; .refused is True below the threshold tuned on the dev benchmarks' TUNE
families. Nothing here calls a neural network.
"""
import numpy as np
from .core import Solver, Result
from .compose import ComposeSolver, Answer, freeze, thaw, kind
from . import sequences as _seq
from . import grids as _grids
from . import numeric as _num

API_VERSION = "1.0"
# thresholds tuned on TUNE families (RESULTS.md): recognised answers are reliable, learned ones need support
T_RECOGNIZE = 0.0
T_LEARN = 0.43
T_COMPOSE = 0.6

_WORD = None
_COMPOSE = {}


def word_solver():
    """Single-step word solver: known relations (lists, rules, Glimmer heads, stored directions) + word learners."""
    global _WORD
    if _WORD is None:
        from . import words as W
        L = W.WordOps(lists=True, weights=True, strings=True, compose=True).learners() + W.word_learners()
        _WORD = Solver(L, threshold=0.0)
    return _WORD


def compose_solver(depth=2, words=True):
    key = (depth, words)
    if key not in _COMPOSE:
        from . import compose as C
        S = ComposeSolver(max_depth=depth, fit_depth=max(0, depth - 1), prefit=depth >= 2, threshold=T_COMPOSE)
        if words:
            S.add_ops(C.word_relation_ops())
        _COMPOSE[key] = S
    return _COMPOSE[key]


def _from_result(r):
    t = T_LEARN if r.kind == "learn" else T_RECOGNIZE
    return Answer(answer=r.answer, confidence=r.confidence, program=r.method, kind=r.kind, loo=r.loo,
                  refused=r.answer is None or r.confidence < t, candidates=r.ranking)


def solve(examples, query, skill=None, depth=2):
    """Answer `query` from (input, output) `examples`, in any skill.

    Order of routes: (1) task recognition (one known operation explains every example), (2) composition of known
    operations and fitted steps found by dynamic programming over value tuples, (3) fitting a new mapping. All
    candidates compete on leave-one-out accuracy minus a description-length cost. `skill` is only a hint
    ('words', 'numbers', 'lists', 'grids'); None infers it from the values.
    """
    ex = [(x, y) for x, y in examples]
    if not ex:
        # a bare sequence carries its own examples: continue it
        if isinstance(query, (list, tuple)) and len(query) >= 3:
            r = predict_next(list(query))
            return Answer(answer=r.answer, confidence=r.confidence, program=r.method, kind="sequence", loo=r.loo,
                          refused=r.refused, candidates=r.ranking)
        return Answer(refused=True)
    xs = [freeze(x) for x, _ in ex]
    words_in = all(isinstance(x, str) for x in xs) and isinstance(query, str)
    comp = compose_solver(depth, words=words_in).solve(ex, query)
    if comp.answer is not None:
        t = T_COMPOSE if comp.kind in ("compose", "compose+learn", "learn+compose") else (T_LEARN if comp.kind == "learn" else T_RECOGNIZE)
        comp.refused = comp.confidence < t
    if words_in:
        w = _from_result(word_solver().solve(ex, query))
        # prefer the single-step word solver unless the composition explains the examples better
        if w.answer is not None and (comp.answer is None or w.confidence >= comp.confidence):
            return w
    return comp


def predict_next(seq, search=True, threshold=0.6):
    return _seq.predict_next(seq, _seq.default_predictors(search=search), threshold=threshold)


def fit_grid(train_pairs):
    return _grids.fit_cellwise(train_pairs)


def fit_function(X, y, boolean=None):
    """Numeric in-context regression / boolean concept learning; learner chosen by leave-one-out.
    Returns (name, predictor, loo_score, ranking)."""
    X = np.asarray(X, float); y = np.asarray(y, float)
    if boolean is None:
        boolean = set(np.unique(y)) <= {0.0, 1.0} and set(np.unique(X)) <= {0.0, 1.0}
    if len(y) <= 5 and not boolean:
        f = _num.ridge_fit(X, y, 1.0)
        return "ridge (small sample)", f, None, []
    return _num.select(X, y, _num.BOOL_LEARNERS if boolean else _num.REG_LEARNERS, classify=boolean)


def induction_copier(space="q08", min_cos=0.35):
    from .induction import FuzzyInduction
    from . import words as W
    V = W.vectors()
    return FuzzyInduction(vec=lambda w: V.vec(space, w), min_cos=min_cos).predict
