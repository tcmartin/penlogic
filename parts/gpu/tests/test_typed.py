"""typed.search against the ICL agent's own DP (icl.compose.ComposeSolver.states, read-only import).

  python -m tests.test_typed SOCKET N DEPTH [seed]
Tasks: N generated number/list tasks (4 examples + query), half made by composing 1..DEPTH+1 ops from the
covered set (so some are reachable, some one step too deep), half random (unreachable). The CPU side runs
ComposeSolver restricted to exactly the same ops (no fitters), in the same process, timed with process_time.
"""
import random, sys, time
import numpy as np
sys.path.insert(0, "/home/trevor/Projects/Research/nonneural-icl")
from icl import compose as C
from gpud.client import GPU
from gpud.kernels.typed import pack, OP_NAMES

sock, N, depth = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
rng = random.Random(seed)
BASE = C.base_ops()
OPS = {k: v for k, v in BASE.items() if k in OP_NAMES}
assert list(OPS) == [n for n in OP_NAMES if n in OPS], "op order differs from icl base_ops"
assert len(OPS) == len(OP_NAMES)


def rand_val(kind):
    if kind == "int":
        return rng.randint(-30, 60)
    return tuple(rng.randint(-9, 20) for _ in range(rng.randint(0, 8)))


def make_task():
    kind = rng.choice(["int", "list", "list"])
    for _ in range(50):
        xs = [rand_val(kind) for _ in range(5)]
        if rng.random() < 0.5:
            vals = list(xs)
            chain = []
            for _ in range(rng.randint(1, depth + 1)):
                cands = [n for n, (k, f, c) in OPS.items() if all(C.kind(v) == k for v in vals)]
                n = rng.choice(cands)
                nv = [C.freeze(OPS[n][1](v)) if OPS[n][1](v) is not None else None for v in vals]
                if any(v is None for v in nv):
                    break
                vals = nv
                chain.append(n)
            ys = vals
        else:
            ys = [rand_val(rng.choice(["int", "list"])) for _ in xs]
        ex = list(zip(xs[:4], ys[:4]))
        return ex, xs[4]
    return [(1, 2)], 3


tasks = [make_task() for _ in range(N)]
arrays, skip = pack(tasks)
import os, pickle
phase = os.environ.get("PHASE", "both")
cache = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "cpu_ref",
                     f"typed_{N}_d{depth}_s{seed}.pkl")
if phase in ("cpu", "both") and not os.path.exists(cache):
    solver = C.ComposeSolver(ops=OPS, fitters={}, max_depth=depth, prefit=False)
    solver.beam = 10 ** 9           # exhaustive: no beam and no state cap (the CPU default beams depth 3)
    solver.max_states = 10 ** 9
    t0 = time.process_time(); tw = time.time()
    cpu_res = []
    for t, (ex, q) in enumerate(tasks):
        xs = tuple(C.freeze(x) for x, _ in ex) + (C.freeze(q),)
        ys = tuple(C.freeze(y) for _, y in ex)
        S = solver.states(xs, ys)
        cpu_res.append((True, list(S[ys][1]), C.freeze(S[ys][2][-1])) if ys in S else (False, None, None))
    cpu_s = time.process_time() - t0; cpu_wall = time.time() - tw
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    pickle.dump({"res": cpu_res, "cpu_s": cpu_s, "cpu_wall": cpu_wall, "load1": os.getloadavg()[0]}, open(cache, "wb"))
    print(f"cpu reference: {N} tasks depth {depth} in {cpu_s:.2f} CPU-s (wall {cpu_wall:.1f} s)")
if phase == "cpu":
    sys.exit(0)
ref = pickle.load(open(cache, "rb"))
cpu_res, cpu_s, cpu_wall = ref["res"], ref["cpu_s"], ref["cpu_wall"]
gpu = GPU("test-typed", socket_path=sock, autostart=False, wait=30, fallback=False)
gpu.call("typed.search", *arrays, depth=depth)   # warm-up
t0 = time.time()
res, info = gpu.call("typed.search", *arrays, depth=depth, info=True)
wall = time.time() - t0
gres = {r["task"]: r for r in info["results"]}
print("packed-out (cpu only):", len(skip), "overflow:", len(info["overflow"]))
ovf = set(info["overflow"])
same = diff = skipped = reached = 0
for t, (ex, q) in enumerate(tasks):
    cpu = cpu_res[t]
    if t in skip or t in ovf:
        skipped += 1
        continue
    g = gres[t]
    ga = C.freeze(g["answer"]) if g["reached"] else None
    gpu_r = (g["reached"], g["program"] if g["reached"] else None, ga)
    if cpu == gpu_r:
        same += 1
        reached += cpu[0]
    else:
        diff += 1
        if diff <= 5:
            print("DIFF", t, ex, q, "cpu", cpu, "gpu", gpu_r)
from tests.record import record
m = info["metrics"]
record(kernel="typed.search", tasks=N, depth=depth, identical=same, different=diff, overflow=skipped, reached=reached,
       cpu_process_s=round(cpu_s, 3), cpu_wall_s=round(cpu_wall, 3), cpu_load1=round(ref["load1"], 1), gpu_run_s=m["run_s"],
       gpu_wall_s=round(wall, 3), speedup_run=round(cpu_s / m["run_s"], 2), value_evals=m.get("value_evals"),
       frontier=m.get("frontier"), peak_mb=m.get("peak_mb"), free_min_mb=m.get("free_min_mb"))
print(f"tasks {N} depth {depth}: identical {same} (reached {reached}), different {diff}, skipped/overflow {skipped}; "
      f"cpu {cpu_s:.2f} CPU-s ({N / cpu_s:.0f} tasks/CPU-s); service run {m['run_s']:.2f} s ({N / m['run_s']:.0f} tasks/s), "
      f"wall {wall:.2f} s; metrics {info['metrics']}")
sys.exit(1 if diff else 0)
