"""Grid kernels against the ARC agent's CPU code (read-only import from the penlogic `arc` worktree).

  python -m tests.test_grids ops SOCKET            every op vs arcsolve.transforms on 400 random grids
  python -m tests.test_grids search SOCKET N DEPTH  grids.search vs arcsolve.search (exhaustive settings)
"""
import json, random, sys, time
import numpy as np
sys.path.insert(0, "/home/trevor/Projects/Research/penlogic/arc")
from gpud.client import GPU
from gpud.kernels.grids import pack_tasks, unpack_predictions, OP_NAMES

mode, sock = sys.argv[1], sys.argv[2]
g = GPU("test-grids", socket_path=sock, autostart=False, wait=5, fallback=False)

if mode == "ops":
    from arcsolve.transforms import build
    CPU = dict(build())
    rng = random.Random(0)
    grids = []
    for _ in range(400):
        h, w = rng.randint(1, 16), rng.randint(1, 16)
        cs = rng.sample(range(10), rng.randint(1, 4))
        p0 = rng.random()
        grids.append(tuple(tuple(0 if rng.random() < p0 else rng.choice(cs) for _ in range(w)) for _ in range(h)))
    # one task per grid, no demonstrations needed: run depth-1 search with one op and read its state? Simpler:
    # use grids.apply (op on grids) kernel.
    X, H, W = pack_tasks([{"train": [], "test": [{"input": gg}]} for gg in grids])[:3]
    bad = 0
    for name in OP_NAMES:
        Xo, Ho, Wo, ok = g.call("grids.apply", X, H, W, op=name)
        nb = 0
        for i, gg in enumerate(grids):
            try:
                c = CPU[name](gg)
            except Exception:
                c = None
            if c is not None and (len(c) > 30 or len(c[0]) > 30 or len(c) == 0 or len(c[0]) == 0):
                c = None
            q = tuple(tuple(int(v) for v in r) for r in Xo[i, :Ho[i], :Wo[i]]) if ok[i] else None
            nb += c != q
        bad += nb
        if nb:
            print(f"{name:14s} mismatches {nb}")
    print("ops checked", len(OP_NAMES), "total mismatches", bad)
    sys.exit(1 if bad else 0)

if mode == "search":
    from arcsolve import search as cs
    from arcsolve.transforms import build
    from arcsolve.g import G
    n, depth = int(sys.argv[3]), int(sys.argv[4])
    src = sys.argv[5] if len(sys.argv) > 5 else "train"
    if src == "train":
        import glob
        files = sorted(glob.glob("/home/trevor/Projects/Research/penlogic/arc-data/data/training/*.json"))[:n]
        tasks = [json.load(open(f)) for f in files]
    else:
        tasks = [json.loads(l) for l in open(src).read().splitlines()[:n]]
    TF = [(nm, f) for nm, f in build() if nm in OP_NAMES]
    order = {nm: i for i, nm in enumerate(OP_NAMES)}
    TF.sort(key=lambda t: order[t[0]])
    cs.VALUE = {}

    class NoKeep(dict):
        def get(self, k, d=None):
            return None
    cs.KEEP = NoKeep()
    import os, pickle
    phase = os.environ.get("PHASE", "both")
    cache = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "cpu_ref",
                         f"grids_{os.path.basename(src)}_{n}_d{depth}.pkl")
    if phase in ("cpu", "both") and not os.path.exists(cache):
        t0 = time.process_time(); tw = time.time()
        cpu_sets = []
        for t, task in enumerate(tasks):
            cs.reset_memo(); cs.KEEP = NoKeep()
            r = cs.search([G(p["input"]) for p in task["train"]], [G(p["output"]) for p in task["train"]],
                          [G(p["input"]) for p in task["test"]], budget=1e9, max_depth=depth, transforms=TF,
                          max_solutions=1000)
            cpu_sets.append(sorted((round(c, 3), tuple(pth), tuple(pr)) for c, pth, pr in r))
        cpu_s = time.process_time() - t0; cpu_wall = time.time() - tw
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        pickle.dump({"sets": cpu_sets, "cpu_s": cpu_s, "cpu_wall": cpu_wall, "load1": os.getloadavg()[0]}, open(cache, "wb"))
        print(f"cpu reference: {len(tasks)} tasks depth {depth} in {cpu_s:.1f} CPU-s (wall {cpu_wall:.1f} s)")
    if phase == "cpu":
        sys.exit(0)
    ref = pickle.load(open(cache, "rb"))
    cpu_sets, cpu_s, cpu_wall = ref["sets"], ref["cpu_s"], ref["cpu_wall"]
    g.call("grids.search", *pack_tasks(tasks[:20]), depth=depth, max_solutions=1000)  # warm-up (kernels, allocator)
    t0 = time.time()
    gmode = os.environ.get("GRAPH")
    extra = {} if gmode is None else {"graph": gmode if gmode == "eager" else gmode == "1"}
    if os.environ.get("FUSED") is not None:
        extra["fused"] = os.environ["FUSED"] == "1"
    res, header = g.call("grids.search", *pack_tasks(tasks), depth=depth, max_solutions=1000, info=True, **extra)
    gpu_s = time.time() - t0
    gp = unpack_predictions(header, res)
    agree = dis = 0
    for t in range(len(tasks)):
        gpu_set = sorted((round(c, 3), pth, tuple(pr)) for c, pth, pr in gp.get(t, []))
        if cpu_sets[t] == gpu_set:
            agree += 1
        else:
            dis += 1
            if dis <= 5:
                print("DISAGREE task", t, "cpu", [(c, p) for c, p, _ in cpu_sets[t]][:6], "gpu", [(c, p) for c, p, _ in gpu_set][:6])
    m = header.get("metrics", {})
    print(f"tasks {len(tasks)} depth {depth}: identical {agree}, different {dis}; cpu {cpu_s:.1f} CPU-s "
          f"(wall {cpu_wall:.1f} s), service run {m.get('run_s')} s, wall {gpu_s:.2f} s, metrics {m}")
    from tests.record import record
    record(kernel="grids.search", source=src, tasks=len(tasks), depth=depth, identical=agree, different=dis,
           cpu_process_s=round(cpu_s, 3), cpu_wall_s=round(cpu_wall, 3), cpu_load1=round(ref["load1"], 1),
           gpu_run_s=m.get("run_s"), gpu_wall_s=round(gpu_s, 3),
           speedup_run=round(cpu_s / m["run_s"], 2) if m.get("run_s") else None, grid_evals=m.get("grid_evals"),
           frontier=m.get("frontier"), peak_mb=m.get("peak_mb"), free_min_mb=m.get("free_min_mb"),
           occupancy=m.get("occupancy"), solved=sum(1 for t in range(len(tasks)) if gp.get(t)),
           graph=gmode, fused=m.get("fused"), graph_rows=m.get("graph_rows"), eager_redo=m.get("eager_redo"), graph_error=m.get("graph_error"))
    sys.exit(1 if dis else 0)
