"""Program search on random-program sequences (harder families), small and targeted.
TUNE: prog_small (+,-,* programs of size 3-5). HELD: prog_mod (programs using %, //, max, min, |a-b|, size 5-7),
prog_big (+,-,* programs of size 9-11, beyond the search budget), trib_like, interleave3.
Search budget: expressions up to size 6. Configs: full library without search, with search.
  python -m bench.seq_search [n_per_family]"""
import os, sys, json, random, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from icl import sequences as S
from bench import seq_bench as SB
import bench.analyze as A

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
rng = random.Random(5)
fams = [("tune", "prog_small"), ("held", "prog_mod"), ("held", "prog_big"), ("held", "trib_like"), ("held", "interleave3")]
base = S.default_predictors(search=False)
srch = base + [S.p_search(6)]
S.COST["search6"] = 0.09
rows = []
t0 = time.time()
for split, fam in fams:
    for _ in range(n):
        seq, gold = SB.gen(fam, rng)
        row = {"split": split, "family": fam}
        for name, P in (("full", base), ("full+search", srch)):
            r = S.predict_next(seq, P, threshold=0.0)
            row[name] = [None if r.answer is None else r.answer == gold, r.confidence, r.method]
        rows.append(row)
    print(fam, f"{time.time() - t0:.0f}s", flush=True)
with open(os.path.join(ROOT, "results", "seq_search_rows.jsonl"), "w") as fo:
    for r in rows:
        fo.write(json.dumps(r) + "\n")
for c in ("full", "full+search"):
    t = A.pick_threshold([(r[c][0], r[c][1]) for r in rows if r["split"] == "tune"])
    for fam in [f for _, f in fams]:
        print(f"{c:12s} thr {t:.2f} {fam:12s} {A.fmt(A.stats([(r[c][0], r[c][1]) for r in rows if r['family'] == fam], t))}")
