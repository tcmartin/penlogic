"""End-to-end, whole-job runs of each consumer's own workload, CPU path vs gpud path (AGENTS.md throughput rules:
whole job after warm-up, identical outputs checked). Each run writes its outputs and a timing record.

  python tools/e2e.py continual cpu|gpu OUTDIR        nonneural-continual bench.weights_stream part A (whole job)
  python tools/e2e.py arc cpu|gpu OUTDIR [N] [DEPTH]  gen.make.stream("train", N) tasks, searched over the 46 ops
  python tools/e2e.py icl cpu|gpu OUTDIR [N]          compose_bench number/list templates, ComposeSolver dp2
  python tools/e2e.py compare KIND OUTDIR             outputs of the cpu and gpu runs identical?

The gpu mode expects the service to be up (it is warmed with a small job first; that time is not counted).
"""
import json, os, pickle, random, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def timed(fn):
    t, c = time.time(), time.process_time()
    r = fn()
    return r, time.time() - t, time.process_time() - c


def write(out, kind, mode, wall, cpu, extra):
    rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": kind, "mode": mode, "wall_s": round(wall, 2),
           "process_s": round(cpu, 2), "load1": round(os.getloadavg()[0], 1)}
    rec.update(extra)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"{kind}_{mode}_timing.json"), "w") as f:
        json.dump(rec, f, indent=1)
    with open(os.path.join(ROOT, "results", "e2e.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


def gpu_stats(client):
    try:
        return client.stats().get("clients", {}).get(client.client)
    except Exception:
        return None


def continual(mode, out):
    sys.path.insert(0, "/home/trevor/Projects/Research/nonneural-continual")
    if mode == "gpu":
        from gpud.adapters import continual as gc
        gc.install()
        import numpy as np
        gc.GpuScatter(8).update(np.ones((4, 8)), [0, 0, 1, 1]).adapter(2)    # warm-up: kernels, allocator
    import bench.weights_stream as WS
    d = os.path.join(out, f"continual_{mode}")
    os.makedirs(d, exist_ok=True)          # part_a expects its output folder to exist
    _, wall, cpu = timed(lambda: WS.part_a(d))
    extra = {"workload": "nonneural-continual bench.weights_stream part A (whole job)"}
    if mode == "gpu":
        from gpud.adapters import continual as gc
        extra["gpu_client"] = gpu_stats(gc.gpu())
    write(out, "continual", mode, wall, cpu, extra)


def arc(mode, out, n=500, depth=3):
    sys.path.insert(0, "/home/trevor/Projects/Research/penlogic/arc")
    from gen.make import stream
    from gpud.adapters import arc as A
    tasks, gw, gc_ = timed(lambda: list(stream("train", n, start=0)))
    if mode == "gpu":
        A.search(tasks[:16], depth=2)                                          # warm-up
        info = []
        res, wall, cpu = timed(lambda: A.search(tasks, depth=depth, per_call=256, info=info))
        extra = {"gpu_client": gpu_stats(A.gpu()), "devices": [m.get("device") for m in info],
                 "service_run_s": round(sum(m.get("metrics", {}).get("run_s", 0) for m in info), 2)}
    else:
        res, wall, cpu = timed(lambda: A.cpu_search(tasks, depth, 6))
        extra = {}
    pickle.dump(res, open(os.path.join(out, f"arc_{mode}.pkl"), "wb"))
    extra.update({"workload": f"gen.make.stream('train', {n}) tasks, search depth {depth} over the 46 ops",
                  "generation_wall_s": round(gw, 2), "tasks": len(tasks), "solved": sum(1 for r in res if r)})
    write(out, "arc", mode, wall + gw, cpu + gc_, extra)


def icl(mode, out, n=4):
    sys.path.insert(0, "/home/trevor/Projects/Research/nonneural-icl")
    from icl import compose as C
    import bench.compose_bench as B
    from gpud.kernels.typed import OP_NAMES
    rng = random.Random(0)
    T = [t for t in B.templates() if t[0] in ("numbers", "lists")]
    tasks, gold = [], []
    for t in T:
        for k in (3, 5):
            for _ in range(n):
                m = None
                for _ in range(20):
                    m = B.make(t, k, rng)
                    if m is not None:
                        break
                if m is not None:
                    ex, (q, g) = m
                    tasks.append((ex, q)); gold.append(g)
    ops = {k: v for k, v in C.base_ops().items() if k in OP_NAMES}
    S = C.ComposeSolver(ops=ops, threshold=0.0, **B.CONFIGS["dp2"])
    extra = {"workload": f"compose_bench number/list templates ({len(tasks)} tasks), ComposeSolver dp2 over the "
                         f"{len(ops)} base int/list ops"}

    def job():
        if mode == "gpu":
            from gpud.adapters.icl import GpuStates
            gs = GpuStates(S)
            assert gs.why_not is None, gs.why_not
            gs.prefetch(tasks)
            gs.install()
            extra["states_from"] = gs.stats
        return [S.solve(ex, q) for ex, q in tasks]
    if mode == "gpu":
        from gpud.adapters.icl import GpuStates
        GpuStates(C.ComposeSolver(ops=ops, threshold=0.0, **B.CONFIGS["dp2"])).prefetch(tasks[:8])   # warm-up
    res, wall, cpu = timed(job)
    answers = [(None if r.answer is None else C.freeze(r.answer), r.program, round(r.confidence, 6)) for r in res]
    pickle.dump(answers, open(os.path.join(out, f"icl_{mode}.pkl"), "wb"))
    extra["right"] = sum(1 for a, g in zip(answers, gold) if a[0] is not None and a[0] == C.freeze(g))
    extra["tasks"] = len(tasks)
    if mode == "gpu":
        from gpud.adapters import icl as I
        extra["gpu_client"] = gpu_stats(I.gpu())
    write(out, "icl", mode, wall, cpu, extra)


def compare(kind, out):
    if kind == "continual":
        a = json.load(open(os.path.join(out, "continual_cpu", "weights_A.json")))
        b = json.load(open(os.path.join(out, "continual_gpu", "weights_A.json")))
        same = a.get("R") == b.get("R") and a.get("cross") == b.get("cross")
        print("continual: accuracy tables identical:", same)
        return same
    a = pickle.load(open(os.path.join(out, f"{kind}_cpu.pkl"), "rb"))
    b = pickle.load(open(os.path.join(out, f"{kind}_gpu.pkl"), "rb"))
    same = sum(x == y for x, y in zip(a, b))
    print(f"{kind}: identical {same}/{len(a)}")
    return same == len(a)


if __name__ == "__main__":
    kind, mode, out = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out, exist_ok=True)
    if kind == "compare":
        sys.exit(0 if compare(mode, out) else 1)
    args = [int(x) for x in sys.argv[4:]]
    {"continual": continual, "arc": arc, "icl": icl}[kind](mode, out, *args)
