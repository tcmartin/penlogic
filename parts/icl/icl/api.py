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

API_VERSION = "1.6"
BUDGET_S = 40.0  # round 3: anytime search; solve() returns its best candidate after about this many seconds
# thresholds tuned on TUNE families (RESULTS.md): recognised answers are reliable, learned ones need support
T_RECOGNIZE = 0.0
T_LEARN = 0.43
T_COMPOSE = 0.5   # round 5: tuned on the round 2-3 blind sets (dev), weighting wrong answers double (bench/dev_rounds.py)
T_COMPOSE_LEARN = 0.43  # after round 5: back to the earlier value (0.3, tuned on rounds 2-3, let wrong cell rules through on round 5)
# round 5 confidence rule (data/conf_rule.json): sigmoid((data bits - program bits in the explored space - margin) / scale)
MDL_MARGIN, MDL_SCALE, AGREE_PENALTY = -6.0, 2.0, 1.0
# round 6: representation fitting (icl.repfit) next to the program search
ARC_OPS = True
# round 6: per-route / per-fitter thresholds calibrated by leave-one-family-out (bench/calibrate.py)
import os as _os, json as _json
_THR_PATH = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "data", "thresholds_r6.json")
THRESHOLDS = _json.load(open(_THR_PATH)) if _os.path.exists(_THR_PATH) else {}


def _group(program):
    parts = [p.strip() for p in program.split(" . ")]
    fits = [p for p in parts if p.startswith("fit:")]
    return fits[0] if fits else ("compose" if len(parts) >= 2 else "recognize")
T_REP = 0.6        # answer from the representation fit alone
T_REP_VETO = 0.3   # a representation fit at least this confident that disagrees with the program refuses it
REP_AGREE_BONUS = 0.15
T_RANKER = 0.74  # tuned on the ranker's training families (bench/train_ranker.py)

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


def compose_solver(depth=3, words=True, pool=True, ranker=False):
    """v1.1: `pool` adds the round-2 operation pools (stdlib-mined ops, grid primitives, ARC-mined macros and
    costs when data/arc_mined.json exists); `ranker` uses the learned small-k ranker when data/ranker.json
    exists (its probability is then the confidence)."""
    import os, json
    key = (depth, words, pool, ranker)
    if key not in _COMPOSE:
        from . import compose as C
        S = ComposeSolver(max_depth=depth, fit_depth=min(1, max(0, depth - 1)), prefit=depth >= 2, threshold=T_COMPOSE)
        S.budget_s = BUDGET_S
        S.mdl = "v2"
        S.mdl_margin, S.mdl_scale, S.agree_penalty = MDL_MARGIN, MDL_SCALE, AGREE_PENALTY
        if words:
            S.add_ops(C.word_relation_ops())
        if pool:
            from .stdops import mined_ops_r7
            from . import gridops as GO
            S.add_ops(mined_ops_r7())  # v1.6: + the list grammar (round 7)
            mined = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "arc_mined.json")
            if os.path.exists(mined):
                m = json.load(open(mined))
                S.add_ops(GO.as_ops(costs=m.get("costs", {})))
                S.add_ops(_macros(m))
            else:
                S.add_ops(GO.as_ops())
            S.add_ops(GO.numpy_ops())  # v1.2: grid ops mined from numpy
            S.add_ops(GO.ndimage_ops())  # v1.3: grid ops mined from scipy.ndimage
            if ARC_OPS:
                S.add_ops(GO.arc_ops())  # v1.5: the ARC agent's transforms (arc-freeze-4, read-only copy)
        if _EXTRA_OPS:
            S.add_ops(_EXTRA_OPS)
        S.cost_overrides = dict(_COST_OVERRIDES)
        if ranker:
            from .ranker import Ranker, DEFAULT
            if os.path.exists(DEFAULT):
                S.ranker = Ranker.load(DEFAULT)
        _COMPOSE[key] = S
    return _COMPOSE[key]


def _macros(m):
    from . import compose as C, gridops as GO
    allops = dict(C.base_ops()); allops.update(GO.as_ops())
    out = {}
    for prog in m.get("macros", []):
        parts = [p.strip() for p in prog.split(" . ")]
        if all(p in allops for p in parts):
            fns = [allops[p][1] for p in reversed(parts)]

            def f(g, fns=fns):
                for fn in fns:
                    g = fn(g)
                    if g is None:
                        return None
                return g
            out["macro:" + prog] = ("grid", f, 0.03)
    return out


def _from_result(r):
    t = T_LEARN if r.kind == "learn" else T_RECOGNIZE
    if THRESHOLDS and ("word:" + str(r.kind)) in THRESHOLDS:
        t = THRESHOLDS["word:" + str(r.kind)]
    return Answer(answer=r.answer, confidence=r.confidence, program=r.method, kind=r.kind, loo=r.loo,
                  refused=r.answer is None or r.confidence < t, candidates=r.ranking)


def solve(examples, query, skill=None, depth=3, pool=True, ranker=False, rep=True):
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
            r = predict_next(list(query), threshold=THRESHOLDS.get("seq", 0.6) if THRESHOLDS else 0.6)
            return Answer(answer=r.answer, confidence=r.confidence, program=r.method, kind="sequence", loo=r.loo,
                          refused=r.refused, candidates=r.ranking)
        return Answer(refused=True)
    xs = [freeze(x) for x, _ in ex]
    words_in = all(isinstance(x, str) for x in xs) and isinstance(query, str)
    S = compose_solver(depth, words=words_in, pool=pool, ranker=ranker)
    comp = S.solve(ex, query)
    if comp.answer is not None:
        if S.ranker is not None:
            comp.refused = comp.confidence < T_RANKER
        elif THRESHOLDS:
            comp.refused = comp.confidence < THRESHOLDS.get(_group(comp.program), 0.5)
        else:
            t = T_COMPOSE if comp.kind in ("compose", "compose+learn", "learn+compose") else (T_COMPOSE_LEARN if comp.kind == "learn" else T_RECOGNIZE)
            comp.refused = comp.confidence < t
    if rep and not words_in:
        comp = _combine_rep(comp, ex, query)
    if words_in:
        w = _from_result(word_solver().solve(ex, query))
        # prefer the single-step word solver unless the composition explains the examples better
        if w.answer is not None and (comp.answer is None or w.confidence >= comp.confidence):
            return w
    return comp


def predict_next(seq, search=True, threshold=0.6, extended=True):
    """v1.2: `extended` (default on) adds the grammar-generated sequence library and the wider search grammar."""
    return _seq.predict_next(seq, _seq.default_predictors(search=search, extended=extended), threshold=threshold, agree=extended, budget_s=BUDGET_S if extended else None)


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


# ---------------------------------------------------------------- hooks for consolidated libraries and priors
_EXTRA_OPS = {}
_COST_OVERRIDES = {}


def register_ops(ops):
    """Add operations (name -> (kind, fn, cost), the icl.compose format) to every composition solver, current and
    future. Intended for libraries consolidated from verified episodes (e.g. nonneural-continual)."""
    _EXTRA_OPS.update(ops)
    for S in _COMPOSE.values():
        S.add_ops(ops)


def set_cost_overrides(costs=None, bits=None):
    """Priors from outside: `costs` maps an op name (or "fit:<fitter>") to the search cost used instead of its own;
    `bits` maps the same names to description-length bits used in the confidence. Pass {} to clear."""
    from . import compose as C
    if costs is not None:
        _COST_OVERRIDES.clear(); _COST_OVERRIDES.update(costs)
        for S in _COMPOSE.values():
            S.cost_overrides = dict(_COST_OVERRIDES)
    if bits is not None:
        C.BITS_OVERRIDES.clear(); C.BITS_OVERRIDES.update(bits)


def _combine_rep(comp, ex, query):
    """Round 6: the representation fit (ridge on fixed feature maps) runs next to the program search.
    Agreement raises confidence; a confident disagreement refuses; alone it answers above T_REP."""
    from .repfit import fit_any
    from .compose import freeze
    try:
        ans, info = fit_any(ex, query)
    except Exception:
        ans, info = None, {}
    comp.routes["rep"] = {"answer": ans, **{k: v for k, v in info.items() if k in ("route", "loo", "dof", "confidence")}}
    rc = info.get("confidence", 0.0)
    veto = THRESHOLDS.get("veto", T_REP_VETO) if THRESHOLDS else T_REP_VETO
    bonus = THRESHOLDS.get("bonus", REP_AGREE_BONUS) if THRESHOLDS else REP_AGREE_BONUS
    t_alone = THRESHOLDS.get("rep:" + str(info.get("route")), T_REP) if THRESHOLDS else T_REP
    if ans is None:
        return comp
    if comp.answer is not None and freeze(comp.answer) == ans:
        comp.confidence = min(0.99, max(comp.confidence, rc) + bonus)
        comp.refused = comp.confidence < (THRESHOLDS.get(_group(comp.program), 0.5) if THRESHOLDS else T_COMPOSE_LEARN)
        comp.routes["agreement"] = True
        return comp
    if comp.answer is not None and not comp.refused:
        if rc >= veto:
            comp.refused = True
            comp.routes["agreement"] = False
        return comp
    if rc >= t_alone:
        return Answer(answer=thaw(ans), confidence=rc, program=f"rep:{info.get('route')}", kind="rep", loo=info.get("loo", (0, 0)),
                      refused=False, candidates=comp.candidates, features=comp.features, routes=comp.routes)
    return comp


def fit_representation(examples, learned=True):
    """v1.6: the representation fit as an exportable map. For same-shape grid examples with learned features
    (data/learned_feats.json) returns (RepMap, info): RepMap.predict(grid), RepMap.export() ->
    {"feature_ids", "weights", "xtx", "xty", "lambda", "ops"}. Other value kinds: (None, info) for now."""
    from .repfit import route
    from .compose import freeze
    ex = [(freeze(x), freeze(y)) for x, y in examples]
    r = route(ex)
    if r != "grid":
        return None, {"route": r}
    from .learnfeat import fit_grid_learned, selected_ops
    m, dof = fit_grid_learned(ex, op_names=(None if learned else []))
    return m, {"route": "grid", "dof": dof, "learned_ops": len(m.op_names)}
