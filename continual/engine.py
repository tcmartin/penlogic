"""Wake: icl.solve with a consolidated library version loaded.

The icl library is used through its public pieces only (compose_solver, word_solver, thresholds, and the hooks
`cost_overrides` / `compose.BITS_OVERRIDES` added in b541d14). It is imported from a pinned snapshot
(vendor/icl-b541d14, a `git archive` of nonneural-icl at that commit, data files linked) so the owner's later
changes can't move results under us; set ICL_PATH to use another copy.

Each library version gets its own solver: a shallow copy of icl's cached composition solver with the
version's ops and fitters added (add_ops copies the dict, so the shared solver is untouched) and the
version's cost overrides. The bits overrides are module-global in icl, so they are set before every solve
(one solve at a time per process).
"""
import copy
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ICL_COMMIT = "b541d14"
ICL_PATH = os.environ.get("ICL_PATH", os.path.join(ROOT, "vendor", "icl-" + ICL_COMMIT))
if ICL_PATH not in sys.path:
    sys.path.insert(0, ICL_PATH)

from icl import api as icl_api  # noqa: E402
from icl import compose as C  # noqa: E402
from icl.compose import Answer, freeze, thaw, kind  # noqa: E402

BUDGET_S = float(os.environ.get("CONTINUAL_BUDGET", "40"))


class LibFirstSolver(C.ComposeSolver):
    """icl's ComposeSolver with one change in the DP (freeze-3): every state of every layer gets the library ops,
    outside the 4,000-state cap and the half-budget cut; base ops then fill the table as before. On blind stream 1
    the mixed stage needed "a base op, then a library op" (collapse runs, then the lifted swap-ends); the library op
    was never applied to that state because the state table had filled before icl's loop reached it."""

    def states(self, xs, ys=None):
        layer = {xs[:-1]: (0.0, (), xs)}
        best = dict(layer)
        lib_ops = [(n, v) for n, v in self.ops.items() if n.startswith("lib:")]
        base_ops = [(n, v) for n, v in self.ops.items() if not n.startswith("lib:")]
        for depth in range(1, self.max_depth + 1):
            nxt = {}
            for key, (cost, path, vals) in layer.items():  # pass A: library ops on every state
                if self._late(0.9):
                    break
                for name, (k, fn, c) in lib_ops:
                    if any(kind(v) != k for v in vals[:-1]):
                        continue
                    nv = self._apply(fn, vals)
                    if nv is None or nv[:-1] == vals[:-1]:
                        continue
                    nk = nv[:-1]
                    nc = cost + self.cost_overrides.get(name, c) + self.depth_cost
                    if nk in best and best[nk][0] <= nc:
                        continue
                    best[nk] = nxt[nk] = (nc, path + (name,), nv)
            for key, (cost, path, vals) in layer.items():  # pass B: icl's loop over base ops, with its cap
                if self._late(0.5):
                    break
                for name, (k, fn, c) in base_ops:
                    if any(kind(v) != k for v in vals[:-1]):
                        continue
                    nv = self._apply(fn, vals)
                    if nv is None or nv[:-1] == vals[:-1]:
                        continue
                    nk = nv[:-1]
                    nc = cost + self.cost_overrides.get(name, c) + self.depth_cost
                    if nk in best and best[nk][0] <= nc:
                        continue
                    best[nk] = nxt[nk] = (nc, path + (name,), nv)
                    if len(best) > self.max_states:
                        break
            layer = nxt
            if ys is not None and tuple(ys) in best:
                break
            if ys is not None and self.grid_beam and len(layer) > self.grid_beam and all(kind(y) == "grid" for y in ys):
                top = sorted(layer.items(), key=lambda kv: -self._grid_score(kv[0], ys))[:self.grid_beam]
                layer = dict(top)
            elif ys is not None and depth + 1 >= 3 and len(layer) > self.beam:
                top = sorted(layer.items(), key=lambda kv: (-C._closeness(kv[0], ys), kv[1][0]))[:self.beam]
                layer = dict(top)
            if not layer:
                break
        return best


def base_solver(words):
    S = icl_api.compose_solver(3, words=words, pool=True)
    return S


def base_registry():
    """name -> (kind, fn, cost) for every known op (the words solver has string + relation ops too)."""
    reg = dict(base_solver(False).ops)
    try:
        reg.update(base_solver(True).ops)
    except Exception:
        pass
    return reg


class Engine:
    """Builds and caches a solver per (version id, words)."""

    def __init__(self, budget_s=BUDGET_S, max_states=None, beam=None):
        """max_states / beam: None keeps icl's settings; the sleep's deep engine raises them (discovery during sleep)."""
        self.budget_s = budget_s
        self.max_states, self.beam = max_states, beam
        self._cache = {}

    def solver(self, version, words, extra=None, extra_key=None):
        key = (version.vid if version is not None else None, words, extra_key)
        if key not in self._cache:
            B = base_solver(words)
            S = copy.copy(B)
            if version is not None and version.active:
                S.__class__ = LibFirstSolver
            S.ops = dict(B.ops)
            S.fitters = dict(B.fitters)
            S.cost_overrides = {}
            S.budget_s = self.budget_s
            if self.max_states:
                S.max_states = self.max_states
            if self.beam:
                S.beam = self.beam
                S.grid_beam = max(S.grid_beam, self.beam // 3)
            if version is not None:
                ops, fitters = version.ops_and_fitters()
                # freeze-2: library ops go first. icl's DP expands states in insertion order and stops adding
                # states at max_states (and at half its time budget), so ops appended last were rarely composed
                # at depth 2 under load; the library is the higher-prior part of the grammar, so it is searched
                # first (as DreamCoder enumerates by prior)
                merged = dict(ops)
                merged.update(S.ops)
                S.ops = merged
                S.fitters.update(fitters)
                S.cost_overrides = dict(version.costs)
            if extra:
                S.fitters.update(extra)
            if len(self._cache) > 6:
                self._cache.pop(next(iter(self._cache)))
            self._cache[key] = S
        return self._cache[key]

    def solve(self, version, examples, query, extra=None, extra_key=None):
        """icl.api.solve, with the version's library and priors. Returns (Answer, seconds)."""
        t0 = time.time()
        C.BITS_OVERRIDES.clear()
        if version is not None:
            C.BITS_OVERRIDES.update(version.bits)
        ex = [(x, y) for x, y in examples]
        if not ex:
            a = icl_api.solve(ex, query)
            return a, time.time() - t0
        xs = [freeze(x) for x, _ in ex]
        words_in = all(isinstance(x, str) for x in xs) and isinstance(query, str)
        S = self.solver(version, words_in, extra, extra_key)
        try:
            comp = S.solve(ex, query)
        except Exception:
            comp = Answer(refused=True)
        if comp.answer is not None:
            t = icl_api.T_COMPOSE if comp.kind in ("compose", "compose+learn", "learn+compose") else (
                icl_api.T_LEARN if comp.kind == "learn" else icl_api.T_RECOGNIZE)
            comp.refused = comp.confidence < t
        out = comp
        if words_in:
            try:
                w = icl_api._from_result(icl_api.word_solver().solve(ex, query))
                if w.answer is not None and (comp.answer is None or w.confidence >= comp.confidence):
                    out = w
            except Exception:
                pass
        C.BITS_OVERRIDES.clear()
        return out, time.time() - t0


def split_program(prog):
    """'a . b . c' (applied right to left) -> ['c', 'b', 'a'] in application order."""
    if not prog or prog == "identity":
        return []
    return [p.strip() for p in reversed(prog.split(" . "))]
