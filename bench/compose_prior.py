"""Does a prior learned from solved TUNE tasks help on HELD-OUT compositions? (library learning)

Reads the programs that were right on TUNE templates in results/compose_rows.jsonl (config dp2), lowers the
cost of the operations they used (ComposeSolver.learn_prior), then draws fresh tasks (new seed) from HELD
templates of the word, number and list skills and compares the plain DP with the DP plus prior.

  python -m bench.compose_prior [n_per_template]
"""
import os, sys, json, random, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from icl import compose as C
from bench import compose_bench as B
import bench.analyze as A

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(n=2):
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "results", "compose_rows.jsonl"))]
    progs = [r["dp2"][2] for r in rows if r["split"] == "tune" and r["dp2"][0]]
    rel = C.word_relation_ops()
    plain = C.ComposeSolver(threshold=0.0, **B.CONFIGS["dp2"]).add_ops(rel)
    prior = C.ComposeSolver(threshold=0.0, **B.CONFIGS["dp2"]).add_ops(rel).learn_prior(progs)
    rng = random.Random(7)
    out = []
    t0 = time.time()
    for t in B.templates():
        if B.split_of(t[1]) != "held" or t[0] == "grids":
            continue
        for k in (3, 5):
            for _ in range(n):
                m = B.make(t, k, rng)
                if m is None:
                    continue
                ex, (q, gold) = m
                row = {"skill": t[0], "template": t[1], "shots": k}
                for name, S in (("dp2", plain), ("dp2+prior", prior)):
                    r = S.solve(ex, q)
                    row[name] = [None if r.answer is None else C.freeze(r.answer) == C.freeze(gold), r.confidence, r.program]
                out.append(row)
    with open(os.path.join(ROOT, "results", "compose_prior_rows.jsonl"), "w") as fo:
        for r in out:
            fo.write(json.dumps(r) + "\n")
    print(f"{len(out)} held-out tasks, {time.time() - t0:.0f}s; prior learned from {len(progs)} solved TUNE programs")
    for name in ("dp2", "dp2+prior"):
        for skill in ("words", "numbers", "lists", "all"):
            it = [(r[name][0], 1.0) for r in out if skill == "all" or r["skill"] == skill]
            print(f"{name:10s} {skill:8s} n={len(it):4d} {A.fmt(A.stats(it, 0.0))}  (no threshold)")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
