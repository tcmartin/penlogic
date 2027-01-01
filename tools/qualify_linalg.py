"""Throughput qualification for the (a) kernels on the continual agent's real sizes (Glimmer space, d = 1792).

CPU side: the agent's own code where it exists (nonneural-continual continual.weights: SuffRidge, Scatter,
Scatter.adapter, kernel_ridge_predict), numpy otherwise, in this process (warm, timed with wall clock and
process time). GPU side: the same inputs through gpud; the service's own job metrics give run time. Results
must agree to rounding (relative error printed). Writes one JSON line per workload to results/qualify.jsonl.

    python tools/qualify_linalg.py [SOCKET]
"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "/home/trevor/Projects/Research/nonneural-continual")
from continual.weights import SuffRidge, Scatter, kernel_ridge_predict
from gpud.client import GPU
from gpud import cpu

sock = sys.argv[1] if len(sys.argv) > 1 else None
g = GPU("qualify-linalg", socket_path=sock, autostart=False, wait=60, fallback=False)
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "qualify.jsonl")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
rng = np.random.default_rng(0)
D = 1792


def rel(a, b):
    a = a if isinstance(a, (tuple, list)) else (a,)
    b = b if isinstance(b, (tuple, list)) else (b,)
    return max(float(np.max(np.abs(np.asarray(x, float) - np.asarray(y, float)))) / max(1e-300, float(np.max(np.abs(np.asarray(y, float)))))
               for x, y in zip(a, b))


def timed_cpu(fn, reps=1):
    fn()  # warm
    t, c = time.time(), time.process_time()
    for _ in range(reps):
        r = fn()
    return r, (time.time() - t) / reps, (time.process_time() - c) / reps


def timed_gpu(kernel, *a, reps=3, **p):
    g.call(kernel, *a, **p)  # warm
    best = None
    for _ in range(reps):
        t = time.time()
        r, info = g.call(kernel, *a, info=True, **p)
        w = time.time() - t
        if best is None or info["metrics"]["run_s"] < best[1]["metrics"]["run_s"]:
            best = (r, info, w)
    return best


def report(name, items, unit, cpu_r, cpu_wall, cpu_cpu, gpu_r, info, wall, note=""):
    m = info["metrics"]
    err = rel(gpu_r, cpu_r)
    rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "kernel": name, "items": items, "unit": unit,
           "cpu_wall_s": round(cpu_wall, 4), "cpu_process_s": round(cpu_cpu, 4), "gpu_run_s": m["run_s"],
           "gpu_wall_s": round(wall, 4), "speedup_run": round(cpu_wall / m["run_s"], 2),
           "speedup_wall": round(cpu_wall / wall, 2), "rel_err": err, "peak_mb": m["peak_mb"],
           "free_min_mb": m["free_min_mb"], "occupancy": m.get("occupancy"), "load1": os.getloadavg()[0], "note": note}
    print(json.dumps(rec), flush=True)
    with open(OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")


# 1. sufficient statistics: XᵀX, Xᵀy over 20k Glimmer-feature rows (the agent: SuffRidge.update)
X = rng.standard_normal((20000, D)).astype(np.float32)
Y = rng.standard_normal((20000, 5))
def cpu_gram():
    s = SuffRidge(D, 5)
    for i in range(0, len(X), 2000):
        s.update(X[i:i + 2000], Y[i:i + 2000])
    return s.A, s.b
r, w, c = timed_cpu(cpu_gram)
gr, info, gw = timed_gpu("linalg.gram", X, Y)
report("linalg.gram f64", 20000, "rows", r, w, c, gr, info, gw, "d=1792, agent SuffRidge.update")
gr32, info32, gw32 = timed_gpu("linalg.gram", X, Y, dtype="float32")
report("linalg.gram f32", 20000, "rows", r, w, c, gr32, info32, gw32, "d=1792, float32 on GPU (rel err vs f64 CPU)")

# 2. ridge solve at d = 1792 (SuffRidge.solve), and a sweep of 8 lambdas
A, B = r
s = SuffRidge(D, 5, lam=1.0); s.A, s.b = A, B
r2, w2, c2 = timed_cpu(s.solve)
gr2, info2, gw2 = timed_gpu("linalg.ridge", A, B, lam=1.0)
report("linalg.ridge", 1, "solves", r2, w2, c2, gr2, info2, gw2, "d=1792, agent SuffRidge.solve")
lams = [0.01, 0.1, 0.3, 1, 3, 10, 30, 100]
r3, w3, c3 = timed_cpu(lambda: np.stack([np.linalg.solve(A + l * np.eye(D), B) for l in lams]))
gr3, info3, gw3 = timed_gpu("linalg.ridge", A, B, lam=lams)
report("linalg.ridge sweep", 8, "solves", r3, w3, c3, gr3, info3, gw3, "d=1792, 8 lambdas")

# 3. scatter statistics: 2000 support sets of 10 words, 4 classes (the agent: Scatter.update per episode)
E = 2000
Xs = rng.standard_normal((E * 10, D)).astype(np.float32)
lab = rng.integers(0, 4, E * 10); grp = np.repeat(np.arange(E), 10)
def cpu_scatter():
    sc = Scatter(D)
    for e in range(E):
        sc.update(Xs[e * 10:(e + 1) * 10], lab[e * 10:(e + 1) * 10])
    return sc.Sw, sc.Sb
r4, w4, c4 = timed_cpu(cpu_scatter)
gr4, info4, gw4 = timed_gpu("linalg.scatter", Xs, lab, grp)
report("linalg.scatter", E, "episodes", r4, w4, c4, gr4, info4, gw4, "d=1792, agent Scatter.update")

# 4. the adapter's closed form (two eigh + cholesky at 1792)
sc = Scatter(D)
for e in range(E):
    sc.update(Xs[e * 10:(e + 1) * 10], lab[e * 10:(e + 1) * 10])
r5, w5, c5 = timed_cpu(lambda: sc.adapter(32))
gr5, info5, gw5 = timed_gpu("linalg.adapter", sc.Sw, sc.Sb, nw=sc.nw, nb=sc.nb, r=32)
report("linalg.adapter", 1, "adapters", (np.abs(r5[0]), r5[1]), w5, c5, (np.abs(gr5[0]), gr5[1]), info5, gw5,
       "d=1792, agent Scatter.adapter (|W|: eigenvector signs are arbitrary)")

# 5. few-shot kernel ridge for 5000 episodes (10 support, 5 query, 5 classes): the agent's kernel_ridge_predict
NE = 5000
Fs = rng.standard_normal((NE, 10, D)).astype(np.float32) / 40
ys = np.stack([rng.permutation(np.arange(10) % 5) for _ in range(NE)])     # every class twice per support set
Fq = rng.standard_normal((NE, 5, D)).astype(np.float32) / 40
def cpu_kr():
    return np.stack([kernel_ridge_predict(Fs[i], list(ys[i]), Fq[i])[0] for i in range(NE)])
r6, w6, c6 = timed_cpu(cpu_kr)
Yo = np.eye(5)[ys]
gr6, info6, gw6 = timed_gpu("linalg.kernel_ridge", Fs, Yo, Fq)
report("linalg.kernel_ridge", NE, "episodes", r6, w6, c6, gr6, info6, gw6,
       "10 support x 1792, agent kernel_ridge_predict per episode")

# 6. recursive least squares over 20k rows in blocks of 256 at d = 1792 ... too slow on CPU at full d; use d = 512
d2 = 512
X2, Y2 = X[:20000, :d2].astype(np.float64), Y
P0, W0 = np.eye(d2), np.zeros((d2, 5))
r7, w7, c7 = timed_cpu(lambda: cpu.rls({"block": 256}, P0, W0, X2, Y2))
gr7, info7, gw7 = timed_gpu("linalg.rls", P0, W0, X2, Y2, block=256, reps=2)
report("linalg.rls", 20000, "rows", r7, w7, c7, gr7, info7, gw7, "d=512, block 256 (numpy reference)")

# 7. hashed perceptron scoring (structure parser's core.c score(); numpy reference, the agent's C is faster)
bits, K = 22, 80
wt = rng.standard_normal((1 << bits) + K).astype(np.float32)
feats = rng.integers(0, 2 ** 63, (50000, 80), dtype=np.uint64)
ref = g.ref("hashed-w", wt)
r8, w8, c8 = timed_cpu(lambda: cpu.hashed_score({"bits": bits, "nclass": K}, wt, feats))
gr8, info8, gw8 = timed_gpu("hashed.score", ref, feats, bits=bits, nclass=K)
report("hashed.score", 50000, "rows", r8, w8, c8, gr8, info8, gw8, "80 features x 80 classes, 2^22 table (numpy ref)")
print("stats", g.stats())
