"""Compositions across skills: words, numbers, lists (code-like list functions) and grids.

Task templates: one known op; two known ops (g after f); known then fitted; fitted then known. Templates are
split by their (f, g) pair into TUNE and HELD so a held-out composition was never used to set anything.
Configurations: depth 1 (recognise or fit one step, what the rest of the library does), DP depth 2 with and
without the pre-fit route.

  python -m bench.compose_bench [n_per_template]
"""
import os, sys, json, random, time, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from icl import compose as C
from icl import wordsets as WS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OPS = C.base_ops()


def split_of(name):
    return "tune" if int(hashlib.md5(name.encode()).hexdigest()[:6], 16) % 2 == 0 else "held"


def word_pool(rel):
    return {"plural": WS.PLURAL, "past": WS.PAST, "ing": WS.ING, "comparative": WS.COMPARATIVE,
            "antonym": {a: v[0] for a, v in WS.antonyms().items()}}[rel]


def made_suffix(rng):
    a = rng.choice(["zz", "ix", "ok", "um"])
    return lambda w: w + a


def templates():
    T = []
    for rel in ("plural", "past", "ing", "comparative", "antonym"):
        T.append(("words", f"rel:{rel}", ("rel", rel, None)))
        for g in ("upper", "reverse", "double", "capitalize", "first3"):
            T.append(("words", f"str:{g} . rel:{rel}", ("rel", rel, g)))
        T.append(("words", f"made_suffix . rel:{rel}", ("rel_fit", rel, None)))
        T.append(("words", f"str:upper . made_suffix", ("fit_str", None, "upper")))
    nums = ["square", "double", "digitsum", "succ", "revdigits", "triangular", "cube", "ndigits"]
    for f in nums:
        T.append(("numbers", f"num:{f}", ("num", f, None)))
        for g in nums:
            if g != f:
                T.append(("numbers", f"num:{g} . num:{f}", ("num", f, g)))
        T.append(("numbers", f"affine . num:{f}", ("num_aff", f, None)))
    lists = ["reverse", "sort", "sortdesc", "unique", "sum", "len", "max", "min", "evens", "cumsum", "diff", "map_square", "map_double", "tail"]
    for f in lists:
        T.append(("lists", f"list:{f}", ("list", f, None)))
        for g in lists:
            if g != f:
                T.append(("lists", f"list:{g} . list:{f}", ("list", f, g)))
    T.append(("lists", "list:sort . map_affine", ("list_fit", None, "sort")))
    T.append(("lists", "map_affine . list:reverse", ("list_fit2", "reverse", None)))
    grids = ["rot90", "rot180", "flip_lr", "flip_ud", "transpose", "crop", "upscale2", "mirror_h"]
    for f in grids:
        T.append(("grids", f"grid:{f}", ("grid", f, None)))
        for g in grids:
            if g != f:
                T.append(("grids", f"grid:{g} . grid:{f}", ("grid", f, g)))
        T.append(("grids", f"colormap . grid:{f}", ("grid_fit", f, None)))
        T.append(("grids", f"grid:{f} . colormap", ("fit_grid", None, f)))
    return T


def rand_grid(rng):
    H, W = rng.randint(3, 6), rng.randint(3, 6)
    g = np.zeros((H, W), int)
    for _ in range(rng.randint(2, 5)):
        g[rng.randrange(H), rng.randrange(W)] = rng.randint(1, 9)
    return g


def make(t, shots, rng):
    skill, name, (kind, f, g) = t
    opf = lambda n: OPS[n][1]
    if kind in ("rel", "rel_fit"):
        pool = [(a, b) for a, b in word_pool(f).items() if a != b and a.isalpha()]
        post = (lambda w: opf("str:" + g)(w)) if g else (lambda w: w)
        if kind == "rel_fit":
            post = made_suffix(rng)
        s = rng.sample(pool, shots + 1)
        P = [(a, post(b)) for a, b in s]
    elif kind == "fit_str":
        rule = made_suffix(rng)
        words = [w for w in WS.NOUNS + WS.REG_VERBS if w.isalpha()]
        s = rng.sample(words, shots + 1)
        P = [(w, opf("str:" + g)(rule(w))) for w in s]
    elif kind in ("num", "num_aff"):
        a, b = rng.randint(2, 5), rng.randint(-5, 9)
        xs = rng.sample(range(2, 40 if f not in ("cube", "triangular") else 20), shots + 1)
        def h(x):
            v = opf("num:" + f)(x)
            if kind == "num_aff":
                return a * v + b
            return opf("num:" + g)(v) if g else v
        P = [(x, h(x)) for x in xs]
    elif kind in ("list", "list_fit", "list_fit2"):
        a, b = rng.randint(2, 4), rng.randint(-3, 5)
        P = []
        for _ in range(shots + 1):
            l = tuple(rng.randint(0, 9) for _ in range(rng.randint(3, 7)))
            if kind == "list":
                v = opf("list:" + f)(l)
                v = opf("list:" + g)(v) if g and v is not None and C.kind(v) == "list" else (None if g else v)
            elif kind == "list_fit":
                v = tuple(sorted(a * x + b for x in l))
            else:
                v = tuple(a * x + b for x in l[::-1])
            P.append((l, v))
        if any(v is None for _, v in P):
            return None
    else:
        perm = list(range(10)); c1, c2 = rng.sample(range(1, 10), 2); perm[c1] = c2
        cm = lambda G: C.g2t(np.array(perm)[np.array(G)])
        P = []
        for _ in range(shots + 1):
            gr = C.g2t(rand_grid(rng))
            if kind == "grid":
                v = opf("grid:" + f)(gr)
                v = opf("grid:" + g)(v) if (g and v is not None) else v
            elif kind == "grid_fit":
                v = opf("grid:" + f)(gr); v = cm(v) if v is not None else None
            else:
                v = opf("grid:" + g)(cm(gr))
            P.append((gr, v))
        if any(v is None for _, v in P):
            return None
    if len({C.freeze(y) for _, y in P}) < 2 and len(P) > 2:
        return None
    return P[:-1], P[-1]


CONFIGS = {"depth1": dict(max_depth=1, fit_depth=0, prefit=False), "dp2_noprefit": dict(max_depth=2, fit_depth=1, prefit=False),
           "dp2": dict(max_depth=2, fit_depth=1, prefit=True)}


def run(n=4, shots=(3, 5), seed=0):
    rng = random.Random(seed)
    T = templates()
    rel_ops = C.word_relation_ops()
    solvers = {k: C.ComposeSolver(threshold=0.0, **v).add_ops(rel_ops) for k, v in CONFIGS.items()}
    rows = []
    t0 = time.time()
    for t in T:
        for k in shots:
            for _ in range(n):
                m = None
                for _ in range(20):
                    m = make(t, k, rng)
                    if m is not None:
                        break
                if m is None:
                    continue
                ex, (q, gold) = m
                row = {"skill": t[0], "template": t[1], "split": split_of(t[1]), "shots": k,
                       "depth": 1 if " . " not in t[1] else 2}
                for cname, S in solvers.items():
                    r = S.solve(ex, q)
                    row[cname] = [None if r.answer is None else C.freeze(r.answer) == C.freeze(gold), round(r.confidence, 3), r.program]
                rows.append(row)
        print(t[0], t[1], f"{time.time() - t0:.0f}s", flush=True)
    out = os.path.join(ROOT, "results", "compose_rows.jsonl")
    with open(out, "w") as fo:
        for r in rows:
            fo.write(json.dumps(r) + "\n")
    summarize(rows)


def summarize(rows=None):
    import bench.analyze as A
    if rows is None:
        rows = [json.loads(l) for l in open(os.path.join(ROOT, "results", "compose_rows.jsonl"))]
    res = {}
    for c in CONFIGS:
        t = A.pick_threshold([(r[c][0], r[c][1]) for r in rows if r["split"] == "tune"])
        for skill in ("words", "numbers", "lists", "grids", "all"):
            for depth in (1, 2):
                it = [(r[c][0], r[c][1]) for r in rows if r["split"] == "held" and r["depth"] == depth and (skill == "all" or r["skill"] == skill)]
                if it:
                    s = A.stats(it, t)
                    res.setdefault(c, {})[f"{skill}/depth{depth}"] = s
                    print(f"{c:13s} thr {t:.2f} held {skill:8s} {'single op ' if depth == 1 else 'two steps '} n={len(it):4d} {A.fmt(s)}")
    json.dump(res, open(os.path.join(ROOT, "results", "summary_compose.json"), "w"), indent=1)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "sum":
        summarize()
    else:
        run(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
