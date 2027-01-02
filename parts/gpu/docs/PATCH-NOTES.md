# Patch notes for the consumers' owners (gpud round 2)

Nothing in your repos was edited. Each adapter plugs into a hook your code already has, keeps your CPU code as
the fallback, and logs every fallback to `nonneural-gpu/var/fallbacks.jsonl` (reason and CPU seconds). The
service starts on demand (socket activation); while it can't start (no room beside Glimmer and the distill
teacher under gpu_run.sh's rule), your code runs on the CPU as before, without waiting.

Common lines:

```python
import sys; sys.path.insert(0, "/home/trevor/Projects/Research/nonneural-gpu")
```

## nonneural-continual (scatter statistics and adapter)

```python
from gpud.adapters import continual as gpu_continual
gpu_continual.install()      # once, before building CategoryLearner / WeightState
```

Hook: `continual.weights.Scatter` is replaced by `GpuScatter`, which has the same interface. `update()` only
records the episode; the statistics of all pending episodes are computed in one batched `linalg.scatter` call
the first time `Sw`/`Sb` are read, and `adapter()` runs `linalg.adapter`. Results equal `Scatter` to rounding
(≤ 1e-13 relative). Pickled states contain your own `Scatter` class, so they load without gpud.
Measured (kernels alone, your sizes): scatter 548x, adapter 102x in CPU time. Whole-job number for
`bench.weights_stream A`: see INTEGRATION.md "End-to-end".

## nonneural-icl (ComposeSolver states)

```python
from gpud.adapters.icl import GpuStates
gs = GpuStates(solver)
if gs.why_not is None:           # says why a solver can't be reproduced exactly on the GPU
    gs.prefetch(tasks)           # all tasks at once: one typed.search call
    gs.install()                 # hook: solver.states answers from the prefetch
```

Hook: the solver instance's `states(xs, ys)`. `solve()` runs unchanged on the CPU (fitters, pre-fit,
leave-one-out, ranking) on the same states it would have built. Coverage is the honest limit: the GPU kernel has
the 38 int/list ops of `base_ops()`, so it applies to solvers built from those ops with one uniform cost, no
cost overrides and depth ≤ 2. `api.compose_solver(pool=True)` (the production solver: mined string, int and grid
ops, learned costs, depth 3 with a beam) is not covered; `why_not` says so and the solver runs on the CPU. To
cover it, the kernel needs the mined int/list ops and a string representation.

## penlogic `arc` (program search over the 46 GPU-mirrored ops)

```python
from gpud.adapters import arc as gpu_arc
results = gpu_arc.search(tasks, depth=3)     # per task: [(cost, program, test predictions)], batches of 256
gpu_arc.solve_stream("train", n, start, depth, out_jsonl)     # drop-in for gpu/gsearch.py stream
```

Same results as `arcsolve.search.search(..., transforms=<the 46 ops>, max_depth=depth)` with `VALUE = {}` and
without the KEEP heuristic. The CPU fallback is that same call. Send hundreds of tasks per call.
