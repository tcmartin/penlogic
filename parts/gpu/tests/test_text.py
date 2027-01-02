"""text kernels vs their numpy references (gpud.cpu).  python -m tests.test_text SOCKET [MB]"""
import sys, time, glob
import numpy as np
from gpud.client import GPU
from gpud import cpu
from tests.record import record

sock = sys.argv[1]
mb = float(sys.argv[2]) if len(sys.argv) > 2 else 4
g = GPU("test-text", socket_path=sock, autostart=False, wait=30, fallback=False)
# real text: Python sources from this machine's repos (code LM-like material)
buf = b""
for f in sorted(glob.glob("/home/trevor/Projects/Research/nonneural-icl/icl/*.py")) * 50:
    buf += open(f, "rb").read()
    if len(buf) > mb * 1e6:
        break
data = np.frombuffer(buf[:int(mb * 1e6)], np.uint8)
import os, pickle
phase = os.environ.get("PHASE", "both")
cache = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "cpu_ref", f"text_{mb}.pkl")
if os.path.exists(cache):
    REF = pickle.load(open(cache, "rb"))
else:
    REF = {}
    for k in (3, 6, 11, 24):
        t = time.time(); c = time.process_time()
        r = cpu.ngram_counts({"k": k}, data)
        REF[k] = (r, time.time() - t, time.process_time() - c)
    REF["bm25_pending"] = True
bad = 0
for k in ((3, 6, 11, 24) if phase != "cpu" else ()):
    ref, cw, cc = REF[k]
    g.call("text.ngram_counts", data, k=k)
    out, info = g.call("text.ngram_counts", data, k=k, info=True)
    same = all(np.array_equal(a, b) for a, b in zip(out, ref))
    bad += not same
    m = info["metrics"]
    print(f"ngram k={k}: identical {same}, {len(ref[0])} distinct; numpy {cw:.2f} s wall; gpu run {m['run_s']:.3f} s "
          f"({len(data) / m['run_s'] / 1e6:.0f} MB/s), wall {info['wall_s']:.2f} s")
    record(kernel="text.ngram_counts", k=k, mbytes=mb, identical=same, cpu_wall_s=round(cw, 3), cpu_process_s=round(cc, 3),
           gpu_run_s=m["run_s"], gpu_wall_s=round(info["wall_s"], 3), speedup_run=round(cw / m["run_s"], 2),
           speedup_wall=round(cw / info["wall_s"], 2), peak_mb=m["peak_mb"], free_min_mb=m["free_min_mb"], ref="numpy")
# BM25: 20k documents (256-byte windows of the same text as hashed words), 500 queries
rng = np.random.default_rng(0)
words = np.frombuffer(buf, np.uint8)
V = 50000
D, Q = 20000, 500
lens = rng.integers(20, 120, D)
indptr = np.concatenate([[0], np.cumsum(lens)])
terms = rng.zipf(1.3, indptr[-1]) % V
# collapse duplicates per doc into counts
ind, tf, ip = [], [], [0]
for d in range(D):
    u, c = np.unique(terms[indptr[d]:indptr[d + 1]], return_counts=True)
    ind.append(u); tf.append(c); ip.append(ip[-1] + len(u))
ind, tf, ip = np.concatenate(ind), np.concatenate(tf).astype(np.float32), np.array(ip)
df = np.bincount(ind, minlength=V)
idf = np.log((D - df + 0.5) / (df + 0.5) + 1).astype(np.float32)
qlens = rng.integers(2, 8, Q)
qptr = np.concatenate([[0], np.cumsum(qlens)])
qterms = rng.zipf(1.3, qptr[-1]) % V
if "bm25" not in REF:
    t = time.time()
    REF["bm25"] = (cpu.bm25({}, ip, ind, tf, qptr, qterms, idf), time.time() - t)
    REF.pop("bm25_pending", None)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    pickle.dump(REF, open(cache, "wb"))
(ri, rs), cw = REF["bm25"]
if phase == "cpu":
    print("cpu reference cached"); sys.exit(0)
g.call("text.bm25", ip, ind, tf, qptr, qterms, idf)
(gi, gs), info = g.call("text.bm25", ip, ind, tf, qptr, qterms, idf, info=True)
ok = np.allclose(gs, rs, rtol=1e-4, atol=1e-4)
bad += not ok
m = info["metrics"]
print(f"bm25 {Q} queries x {D} docs: scores equal {ok}; python/numpy {cw:.2f} s; gpu run {m['run_s']:.3f} s, wall {info['wall_s']:.2f} s")
record(kernel="text.bm25", docs=D, queries=Q, identical=bool(ok), cpu_wall_s=round(cw, 3), gpu_run_s=m["run_s"],
       gpu_wall_s=round(info["wall_s"], 3), speedup_run=round(cw / m["run_s"], 2), speedup_wall=round(cw / info["wall_s"], 2),
       peak_mb=m["peak_mb"], free_min_mb=m["free_min_mb"], ref="python postings loop")
sys.exit(1 if bad else 0)
