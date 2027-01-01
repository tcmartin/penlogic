"""Train the small-k ranker (icl/ranker.py) on many generated families; evaluate on held-out templates.

Families: the composition templates of bench/compose_bench.py (TUNE train, HELD evaluate), random compositions
of operations mined from the standard library (split by op pair), made-up word mappings (bench/words_bench.py
TUNE families train, HELD evaluate) and the round-1 grid families (all now dev: train only). k = 2-5 examples.

  python -m bench.train_ranker collect N     -> results/ranker_rows.jsonl
  python -m bench.train_ranker fit           -> data/ranker.json and an evaluation table
"""
import os, sys, json, random, time, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from icl import compose as C
from icl.stdops import mined_ops
from icl import gridops as GO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROWS = os.path.join(ROOT, "results", "ranker_rows.jsonl")


def hsplit(s):
    return "train" if int(hashlib.md5(s.encode()).hexdigest()[:6], 16) % 3 else "eval"


def full_solver():
    S = C.ComposeSolver(max_depth=2, fit_depth=1, prefit=True, threshold=0.0)
    S.add_ops(mined_ops()); S.add_ops(GO.as_ops()); S.add_ops(C.word_relation_ops())
    return S


def std_tasks(rng, n):
    """Random compositions f, g of mined stdlib ops, on random inputs of the op's kind."""
    ops = {k: v for k, v in mined_ops().items()}
    by = {}
    for k, (kind, f, c) in ops.items():
        by.setdefault(kind, []).append(k)
    gen = {"int": lambda: rng.randint(-5, 60), "list": lambda: tuple(rng.randint(0, 9) for _ in range(rng.randint(3, 7))),
           "str": lambda: rng.choice(["cat", "house", "river", "green apple", "level", "sun", "moon light", "banana", "Tree", "hello"]) +
           rng.choice(["", "s", "y", "er"])}
    out = []
    tries = 0
    while len(out) < n and tries < n * 50:
        tries += 1
        kind = rng.choice(["int", "list", "list", "str"])
        f = rng.choice(by[kind])
        two = rng.random() < 0.6
        k = rng.choice([2, 3, 4, 5])
        xs = [gen[kind]() for _ in range(k + 1)]
        ys = [ops[f][1](x) for x in xs]
        name = f
        if any(y is None for y in ys):
            continue
        if two:
            kk = C.kind(ys[0])
            cand = by.get(kk, [])
            if not cand:
                continue
            g = rng.choice(cand)
            ys = [ops[g][1](y) if C.kind(y) == kk else None for y in ys]
            if any(y is None for y in ys):
                continue
            name = g + " . " + f
        if len({C.freeze(y) for y in ys}) < 2:
            continue
        out.append(("std", name, hsplit(name), list(zip(xs[:-1], ys[:-1])), xs[-1], ys[-1]))
    return out


def compose_tasks(rng, n_per):
    from bench import compose_bench as B
    out = []
    for t in B.templates():
        sp = "train" if B.split_of(t[1]) == "tune" else "eval"
        for k in (2, 3, 4):
            for _ in range(n_per):
                m = B.make(t, k, rng)
                if m:
                    ex, (q, a) = m
                    out.append((t[0], t[1], sp, ex, q, a))
    return out


def grid_tasks(rng, n_per):
    from bench import grid_bench as G
    out = []
    for fam in G.TUNE + G.HELD + G.BLIND + G.BLIND2:
        for _ in range(n_per):
            train, (ti, to) = G.make(fam, rng)
            k = rng.choice([2, 3])
            out.append(("grids", fam, "train", [(a.tolist(), b.tolist()) for a, b in train[:k]], ti.tolist(), to.tolist()))
    return out


def word_tasks(rng, n_per):
    from bench import words_bench as W
    out = []
    for sp, fams in (("train", W.MADE_TUNE), ("eval", W.MADE_HELD)):
        for fam in fams:
            for _ in range(n_per):
                k = rng.choice([3, 4, 5])
                ex, q, _ = W.gen_made(fam, k, rng)
                out.append(("words", fam, sp, [tuple(e) for e in ex], q[0], q[1]))
    return out


def collect(n):
    rng = random.Random(0)
    S = full_solver()
    tasks = std_tasks(rng, 6 * n) + compose_tasks(rng, 1) + grid_tasks(rng, max(1, n // 50)) + word_tasks(rng, max(1, n // 20))
    rng.shuffle(tasks)
    t0 = time.time()
    with open(ROWS, "w") as fo:
        for i, (skill, fam, sp, ex, q, gold) in enumerate(tasks):
            try:
                r = S.solve(ex, q)
            except Exception:
                continue
            g = C.freeze(gold)
            feats = [dict(f, ok=C.freeze(f.pop("answer")) == g) for f in r.features]
            fo.write(json.dumps({"skill": skill, "family": fam, "split": sp, "k": len(ex), "default_ok": C.freeze(r.answer) == g if r.answer is not None else None,
                                 "feats": feats}, default=str) + "\n")
            if i % 100 == 0:
                print(i, len(tasks), f"{time.time() - t0:.0f}s", flush=True)


def fit():
    from icl.ranker import Ranker, DEFAULT
    import bench.analyze as A
    rows = [json.loads(l) for l in open(ROWS)]
    tr = [r for r in rows if r["split"] == "train" and r["feats"]]
    ev = [r for r in rows if r["split"] == "eval" and r["feats"]]
    F = [f for r in tr for f in r["feats"]]; Y = [f["ok"] for f in F]
    R = Ranker().fit(F, Y)
    R.save(DEFAULT)

    def choose(r, rank):
        fs = r["feats"]
        if rank:
            ps = [R.prob(f) for f in fs]
            i = int(np.argmax(ps))
            return fs[i]["ok"], ps[i]
        return fs[0]["ok"], fs[0]["loo_conf"]

    print(f"ranker trained on {len(tr)} tasks / {len(F)} candidates; evaluated on {len(ev)} held-out tasks")
    for rank in (False, True):
        t = A.pick_threshold([choose(r, rank) for r in tr])
        for k in (2, 3, 4, 5, "all"):
            it = [choose(r, rank) for r in ev if k == "all" or r["k"] == k]
            if it:
                print(f"{'ranker' if rank else 'LOO+cost':9s} thr {t:.2f} k={k!s:4s} n={len(it):4d} {A.fmt(A.stats(it, t))} | no threshold {A.fmt(A.stats(it, 0.0))}")
        for sk in sorted({r['skill'] for r in ev}):
            it = [choose(r, rank) for r in ev if r["skill"] == sk]
            print(f"{'':9s}          {sk:8s} n={len(it):4d} {A.fmt(A.stats(it, t))}")


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        collect(int(sys.argv[2]) if len(sys.argv) > 2 else 200)
    else:
        fit()
