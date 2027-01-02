"""GPU states for the ICL library's ComposeSolver (nonneural-icl icl/compose.py), for many tasks at once.

    from gpud.adapters.icl import GpuStates
    gs = GpuStates(solver)          # checks the solver is one the GPU reproduces exactly
    gs.prefetch(tasks)              # [(examples, query), ...]: one typed.search call for all of them
    gs.install()                    # hook: solver.states(xs, ys) answers from the prefetched results
    answers = [solver.solve(ex, q) for ex, q in tasks]

solve() only uses the DP states of depth <= fit_depth (1) and the state that reaches the targets, so the GPU
returns exactly those; solve() then runs unchanged on the CPU (fitters, pre-fit, leave-one-out, ranking).
Exact only for solvers whose ops are all among typed.search's 38 int/list ops, with one uniform cost, no cost
overrides, fit_depth <= 1 and max_depth <= 2 (the CPU beams depth 3). Other solvers, tasks of other kinds,
tasks the GPU flags as overflow, and tasks not prefetched go to the solver's own states() (logged).
"""
from ..client import GPU
from ..kernels.typed import pack, OP_NAMES

_gpu = None


def gpu():
    global _gpu
    if _gpu is None:
        _gpu = GPU("icl", wait=0.0, timeout=120.0)
    return _gpu


def _freeze_row(k, iv, L, n):
    return int(iv) if int(k) == 0 else tuple(int(x) for x in L[:int(n)])


class GpuStates:
    def __init__(self, solver):
        self.solver = solver
        self.cache = {}
        self.orig = solver.states
        names = list(solver.ops)
        costs = {c for _, (_, _, c) in solver.ops.items()}
        self.why_not = None
        if not set(names) <= set(OP_NAMES):
            self.why_not = "ops outside the GPU set: " + ", ".join(sorted(set(names) - set(OP_NAMES))[:5])
        elif len(costs) > 1 or getattr(solver, "cost_overrides", {}):
            self.why_not = "non-uniform op costs"
        elif solver.max_depth > 2 or solver.fit_depth > 1:
            self.why_not = "depth > 2 (the CPU beams depth 3)"
        self.names = names
        self.cost = next(iter(costs)) if costs else 0.0
        self.stats = {"gpu": 0, "cpu": 0}

    def prefetch(self, tasks):
        if self.why_not:
            return 0
        from icl.compose import freeze
        arrays, skip = pack(tasks)
        if len(skip) == len(tasks):
            return 0
        res, info = gpu().call("typed.search", *arrays, depth=self.solver.max_depth, ops=self.names,
                               return_states=True, info=True, cpu=lambda p, *a: None, min_mb=32)
        if info.get("device") != "gpu":
            return 0
        t1, o1, k1, iv1, L1, n1, ns1 = res
        ovf = set(info["overflow"])
        dc = self.solver.depth_cost
        byt = {}
        r = 0
        for j in range(len(t1)):
            vals = tuple(_freeze_row(k1[r + i], iv1[r + i], L1[r + i], n1[r + i]) for i in range(int(ns1[j])))
            byt.setdefault(int(t1[j]), []).append((self.names[int(o1[j])], vals))
            r += int(ns1[j])
        for res_t in info["results"]:
            t = res_t["task"]
            if t in ovf or t in skip:
                continue
            ex, q = tasks[t]
            xs = tuple(freeze(x) for x, _ in ex) + (freeze(q),)
            ys = tuple(freeze(y) for _, y in ex)
            S = {xs[:-1]: (0.0, (), xs)}
            c1 = 0.0 + self.cost + dc
            for name, vals in byt.get(t, []):
                S.setdefault(vals[:-1], (c1, (name,), vals))
            if res_t["reached"] and res_t["depth"] >= 2:
                c = 0.0
                for _ in res_t["program"]:
                    c = c + self.cost + dc
                S[ys] = (c, tuple(res_t["program"]), ys + (freeze(res_t["answer"]),))
            self.cache[(xs, ys)] = S
        return len(self.cache)

    def states(self, xs, ys=None):
        S = self.cache.get((xs, ys))
        if S is not None:
            self.stats["gpu"] += 1
            return dict(S)
        self.stats["cpu"] += 1
        return self.orig(xs, ys)

    def install(self):
        self.solver.states = self.states
        return self
