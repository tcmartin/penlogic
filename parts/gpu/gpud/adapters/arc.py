"""GPU program search for the ARC-1/2 agent (penlogic branch `arc`), over its 46 GPU-mirrored ops.

    from gpud.adapters import arc
    results = arc.search(tasks, depth=3)        # per task: [(cost, program, [test predictions])], best first

Same results as the agent's arcsolve.search.search(train_in, train_out, test_in, max_depth=depth,
transforms=<the 46 ops of gpu/tdsl.py>, max_solutions=...) with its learned VALUE ordering off and without the
KEEP shape heuristic; tasks go to the service in batches (hundreds per call). If the service can't take a batch
in time, the agent's own CPU search runs for that batch (logged to var/fallbacks.jsonl).
`solve_stream` is a drop-in for gpu/gsearch.py's `stream` job (same output records).
"""
import json
import sys
import time

from ..client import GPU
from ..kernels.grids import pack_tasks, unpack_predictions, OP_NAMES

ARC = "/home/trevor/Projects/Research/penlogic/arc"
_gpu = None


def gpu():
    global _gpu
    if _gpu is None:
        _gpu = GPU("arc", wait=0.0, timeout=120.0)
    return _gpu


def cpu_search(tasks, depth, max_solutions=6):
    """The agent's own CPU search with the same ops and settings."""
    if ARC not in sys.path:
        sys.path.insert(0, ARC)
    from arcsolve import search as cs
    from arcsolve.transforms import build
    from arcsolve.g import G
    order = {n: i for i, n in enumerate(OP_NAMES)}
    TF = sorted([(n, f) for n, f in build() if n in order], key=lambda t: order[t[0]])

    class NoKeep(dict):
        def get(self, k, d=None):
            return None
    value = cs.VALUE
    cs.VALUE = {}
    out = []
    try:
        for task in tasks:
            cs.reset_memo()
            cs.KEEP = NoKeep()
            r = cs.search([G(p["input"]) for p in task["train"]], [G(p["output"]) for p in task["train"]],
                          [G(p["input"]) for p in task["test"]], budget=1e9, max_depth=depth, transforms=TF,
                          max_solutions=max_solutions)
            out.append(sorted((round(c, 3), tuple(p), tuple(pr)) for c, p, pr in r))
    finally:
        cs.VALUE = value
    return out


def search(tasks, depth=2, max_solutions=6, per_call=256, info=None):
    """Per task: sorted list of (cost, program tuple, test predictions tuple)."""
    out = []
    for i in range(0, len(tasks), per_call):
        batch = tasks[i:i + per_call]

        def cpu(p, *arrays, batch=batch):
            return ("cpu", cpu_search(batch, depth, max_solutions))
        res, meta = gpu().call("grids.search", *pack_tasks(batch), depth=depth, max_solutions=max_solutions,
                               cpu=cpu, info=True, min_mb=64)
        if meta.get("device") == "cpu-fallback":
            out += res[1]
        else:
            sols = unpack_predictions(meta, res)
            out += [sorted((round(c, 3), p, tuple(pr)) for c, p, pr in sols.get(t, [])) for t in range(len(batch))]
        if info is not None:
            info.append(meta)
    return out


def solve_stream(split, n, start, depth, out_path, per=256, hard=False):
    """Drop-in for gsearch.py `stream`: generate tasks with gen.make.stream and record every task's smallest
    fitting programs (here: the breadth-first first solutions, up to 4)."""
    if ARC not in sys.path:
        sys.path.insert(0, ARC)
    from gen.make import stream
    t0 = time.time()
    done = fitted = 0
    buf = []
    with open(out_path, "a") as w:
        it = stream(split, n, start=start, levels=(1, 2, 3) if hard else (0, 1, 2, 3), chain_weight=4 if hard else 1)
        for t in it:
            buf.append(t)
            if len(buf) < per:
                continue
            fitted += _flush(buf, depth, w)
            done += len(buf)
            buf = []
        if buf:
            fitted += _flush(buf, depth, w)
            done += len(buf)
    return {"tasks": done, "fitted": fitted, "seconds": time.time() - t0}


def _flush(buf, depth, w):
    res = search(buf, depth, max_solutions=4, per_call=len(buf))
    fitted = 0
    for task, sols in zip(buf, res):
        progs = [list(p) for _, p, _ in sols] or None
        w.write(json.dumps({"id": task["id"], "gen": task["gen"], "level": task["level"], "programs": progs}) + "\n")
        fitted += progs is not None
    return fitted
