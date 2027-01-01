"""Throughput qualification for the (a) kernels on the continual agent's real sizes (Glimmer space, d = 1792).

CPU side: the agent's own code where it exists (nonneural-continual continual.weights: SuffRidge, Scatter,
Scatter.adapter, kernel_ridge_predict), numpy otherwise, warm, timed with wall clock and process time; cached in
results/cpu_ref/linalg.pkl (PHASE=cpu computes it, PHASE=gpu only compares). GPU side: the same inputs through
gpud, best of 3 warm runs by the service's own run time. Results must agree to rounding (relative error shown).
One JSON line per workload goes to results/qualify.jsonl.

    PHASE=cpu|gpu|both python tools/qualify_linalg.py [SOCKET]
"""
import json, os, pickle, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, "/home/trevor/Projects/Research/nonneural-continual")
from continual.weights import SuffRidge, Scatter, kernel_ridge_predict
from gpud import cpu
from tests.record import record

phase = os.environ.get("PHASE", "both")
sock = sys.argv[1] if len(sys.argv) > 1 else None
CACHE = os.path.join(ROOT, "results", "cpu_ref", "linalg.pkl")
D = 1792
rng = np.random.default_rng(0)

# ---------------- workloads (deterministic inputs)
X = rng.standard_normal((20000, D)).astype(np.float32)
Y = rng.standard_normal((20000, 5))
E = 2000
Xs = rng.standard_normal((E * 10, D)).astype(np.float32)
lab = rng.integers(0, 4, E * 10)
grp = np.repeat(np.arange(E), 10)
NE = 5000
Fs = rng.standard_normal((NE, 10, D)).astype(np.float32) / 40
ys = np.stack([rng.permutation(np.arange(10) % 5) for _ in range(NE)])
Fq = rng.standard_normal((NE, 5, D)).astype(np.float32) / 40
d2 = 512
X2 = X[:, :d2].astype(np.float64)
bits, K = 22, 80
wt = rng.standard_normal((1 << bits) + K).astype(np.float32)
feats = rng.integers(0, 2 ** 63, (50000, 80), dtype=np.uint64)
lams = [0.01, 0.1, 0.3, 1, 3, 10, 30, 100]


def cpu_gram():
    s = SuffRidge(D, 5)
    for i in range(0, len(X), 2000):
        s.update(X[i:i + 2000], Y[i:i + 2000])
    return s.A, s.b


def cpu_scatter():
    sc = Scatter(D)
    for e in range(E):
        sc.update(Xs[e * 10:(e + 1) * 10], lab[e * 10:(e + 1) * 10])
    return sc


def timed(fn, reps=1):
    fn()
    t, c = time.time(), time.process_time()
    for _ in range(reps):
        r = fn()
    return r, (time.time() - t) / reps, (time.process_time() - c) / reps


if phase in ("cpu", "both") and not os.path.exists(CACHE):
    ref = {}
    ref["gram"] = timed(cpu_gram)
    A, B = ref["gram"][0]
    s = SuffRidge(D, 5, lam=1.0); s.A, s.b = A, B
    ref["ridge"] = timed(s.solve)
    ref["ridge_sweep"] = timed(lambda: np.stack([np.linalg.solve(A + l * np.eye(D), B) for l in lams]))
    r = timed(cpu_scatter)
    sc = r[0]
    ref["scatter"] = ((sc.Sw, sc.Sb), r[1], r[2])
    ref["scatter_n"] = (sc.nw, sc.nb)
    r = timed(lambda: sc.adapter(32))
    ref["adapter"] = ((np.abs(r[0][0]), r[0][1]), r[1], r[2])
    ref["kernel_ridge"] = timed(lambda: np.stack([kernel_ridge_predict(Fs[i], list(ys[i]), Fq[i])[0] for i in range(NE)]))
    ref["rls"] = timed(lambda: cpu.rls({"block": 256}, np.eye(d2), np.zeros((d2, 5)), X2, Y))
    ref["hashed"] = timed(lambda: cpu.hashed_score({"bits": bits, "nclass": K}, wt, feats))
    ref["load1"] = os.getloadavg()[0]
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    pickle.dump(ref, open(CACHE, "wb"))
    print("cpu reference done", {k: (round(v[1], 3), round(v[2], 3)) for k, v in ref.items() if isinstance(v, tuple) and len(v) == 3})
if phase == "cpu":
    sys.exit(0)

from gpud.client import GPU
g = GPU("qualify-linalg", socket_path=sock, autostart=False, wait=600, fallback=False)
ref = pickle.load(open(CACHE, "rb"))


def rel(a, b):
    a = a if isinstance(a, (tuple, list)) else (a,)
    b = b if isinstance(b, (tuple, list)) else (b,)
    return max(float(np.max(np.abs(np.asarray(x, float) - np.asarray(y, float)))) /
               max(1e-300, float(np.max(np.abs(np.asarray(y, float))))) for x, y in zip(a, b))


def run(name, key, items, unit, note, kernel, *args, post=lambda r: r, **params):
    try:
        _run(name, key, items, unit, note, kernel, *args, post=post, **params)
    except Exception as e:                 # one failing kernel must not hide the others
        rec = record(kernel=name, items=items, unit=unit, failed=repr(e)[:300], note=note)
        print(json.dumps(rec), flush=True)


def _run(name, key, items, unit, note, kernel, *args, post=lambda r: r, **params):
    g.call(kernel, *args, **params)       # warm
    best = None
    for _ in range(3):
        t = time.time()
        r, info = g.call(kernel, *args, info=True, **params)
        w = time.time() - t
        if best is None or info["metrics"]["run_s"] < best[1]["metrics"]["run_s"]:
            best = (r, info, w)
    r, info, w = best
    cr, cw, cc = ref[key]
    m = info["metrics"]
    rec = record(kernel=name, items=items, unit=unit, cpu_wall_s=round(cw, 4), cpu_process_s=round(cc, 4),
                 gpu_run_s=m["run_s"], gpu_wall_s=round(w, 4), speedup_run=round(cc / m["run_s"], 2),
                 speedup_wall_vs_cpu_wall=round(cw / w, 2), rel_err=rel(post(r), cr), peak_mb=m["peak_mb"],
                 free_min_mb=m["free_min_mb"], occupancy=m.get("occupancy"), oom_retries=m.get("oom_retries"),
                 chunks=m.get("chunks"), cpu_load1=round(ref["load1"], 1), note=note)
    print(json.dumps(rec), flush=True)


run("linalg.gram f64", "gram", 20000, "rows", "d=1792 fp64 vs agent SuffRidge.update", "linalg.gram", X, Y)
run("linalg.gram f32", "gram", 20000, "rows", "d=1792, fp32 on GPU vs fp64 CPU", "linalg.gram", X, Y, dtype="float32")
A, B = ref["gram"][0]
run("linalg.ridge", "ridge", 1, "solves", "d=1792 vs SuffRidge.solve", "linalg.ridge", A, B, lam=1.0)
run("linalg.ridge sweep", "ridge_sweep", 8, "solves", "d=1792, 8 lambdas", "linalg.ridge", A, B, lam=lams)
run("linalg.scatter", "scatter", E, "episodes", "2000 support sets x 10 rows, d=1792 vs Scatter.update",
    "linalg.scatter", Xs, lab, grp)
Sw, Sb = ref["scatter"][0]
nw, nb = ref["scatter_n"]
run("linalg.adapter", "adapter", 1, "adapters", "d=1792 vs Scatter.adapter (|W|)", "linalg.adapter", Sw, Sb,
    nw=nw, nb=nb, r=32, post=lambda r: (np.abs(r[0]), r[1]))
run("linalg.kernel_ridge", "kernel_ridge", NE, "episodes", "10 support x 1792 vs kernel_ridge_predict per episode",
    "linalg.kernel_ridge", Fs, np.eye(5)[ys], Fq)
run("linalg.rls", "rls", 20000, "rows", "d=512, blocks of 256 (numpy reference)", "linalg.rls", np.eye(d2),
    np.zeros((d2, 5)), X2, Y, block=256)
run("hashed.score", "hashed", 50000, "rows", "80 features x 80 classes, 2^22 table, numpy reference",
    "hashed.score", g.ref("qual-hashed-w", wt), feats, bits=bits, nclass=K)
print("stats", g.stats())
