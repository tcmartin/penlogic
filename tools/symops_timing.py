"""ICL's ported grid ops on the GPU (grids.icl_apply) vs ICL's own callables on the CPU: every grid of the first
N public ARC training tasks (inputs and outputs), identical results, CPU process time vs service run time."""
import glob, json, sys, time
sys.path.insert(0, "/home/trevor/Projects/Research/nonneural-icl")
from icl import gridops as GO
from gpud.client import GPU
from gpud.kernels import symops
from gpud.kernels.grids import pack_tasks
from tests.record import record
n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
ops = GO.arc_ops()
grids = []
for f in sorted(glob.glob("/home/trevor/Projects/Research/penlogic/arc-data/data/training/*.json"))[:n]:
    t = json.load(open(f))
    for pr in t["train"] + t["test"]:
        grids += [pr["input"], pr["output"]]
X, H, W = pack_tasks([{"train": [], "test": [{"input": g}]} for g in grids])[:3]
g = GPU("symops", autostart=False, wait=60, timeout=600)
for name in symops.ICL_OPS:
    if name not in ops:
        continue
    f = ops[name][1]
    t = time.process_time()
    cpu = [f(tuple(tuple(r) for r in gg)) for gg in grids]
    cs = time.process_time() - t
    g.call("grids.icl_apply", X[:8], H[:8], W[:8], op=name)        # warm-up
    (xo, ok), info = g.call("grids.icl_apply", X, H, W, op=name, info=True)
    gpu = [tuple(tuple(int(v) for v in r) for r in xo[i, :H[i], :W[i]].tolist()) if ok[i] else None for i in range(len(grids))]
    same = sum(a == b for a, b in zip(cpu, gpu))
    m = info["metrics"]
    rec = record(kernel="grids.icl_apply", op=name, grids=len(grids), identical=f"{same}/{len(grids)}",
                 cpu_process_s=round(cs, 3), gpu_run_s=m["run_s"], speedup_run=round(cs / m["run_s"], 2),
                 peak_mb=m["peak_mb"], chunks=m["chunks"])
    print(json.dumps(rec), flush=True)
