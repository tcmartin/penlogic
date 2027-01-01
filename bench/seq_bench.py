"""Sequence continuation with new patterns, whole families held out.

  python -m bench.seq_bench [n_per_family]
"""
import os, sys, json, random, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from icl import sequences as S

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LET = "abcdefghijklmnopqrstuvwxyz"


def gen(fam, rng):
    n = rng.randint(6, 9)
    r = rng.randint
    if fam == "arith":
        a, d = r(-20, 50), r(-9, 12) or 3
        s = [a + d * i for i in range(n + 1)]
    elif fam == "geom":
        a, q = r(1, 5), rng.choice([2, 3, -2, 4, 5])
        n = min(n, 7); s = [a * q ** i for i in range(n + 1)]
    elif fam == "period":
        p = r(2, 5); motif = [r(0, 20) for _ in range(p)]
        while len(set(motif)) < 2:
            motif = [r(0, 20) for _ in range(p)]
        n = max(n, 2 * p + 1); s = [motif[i % p] for i in range(n + 1)]
    elif fam == "period_letters":
        p = r(2, 4); motif = rng.sample(LET, p)
        n = max(n, 2 * p + 1); s = [motif[i % p] for i in range(n + 1)]
    elif fam == "fib_like":
        s = [r(0, 9), r(1, 9)]
        while len(s) < n + 1:
            s.append(s[-1] + s[-2])
    elif fam == "quad":
        a, b, c = r(1, 4), r(-5, 5), r(-10, 10)
        s = [a * i * i + b * i + c for i in range(n + 1)]
    elif fam == "alt_add":
        a, b = r(1, 9), r(-9, 9)
        s = [r(0, 20)]
        for i in range(n):
            s.append(s[-1] + (a if i % 2 == 0 else b))
    elif fam == "interleave2":
        a, d, b, e = r(0, 20), r(1, 5), r(50, 80), r(-5, -1)
        s = [(a + d * (i // 2)) if i % 2 == 0 else (b + e * (i // 2)) for i in range(n + 1)]
    # ---- held-out families
    elif fam == "cubic":
        a, b = r(1, 2), r(-3, 3)
        s = [a * i ** 3 + b * i for i in range(n + 1)]
    elif fam == "affine_rec":
        c, d = rng.choice([2, 3, -2]), r(-3, 5) or 1
        s = [r(1, 5)]
        n = min(n, 7)
        while len(s) < n + 1:
            s.append(c * s[-1] + d)
    elif fam == "motif_shift":
        p = r(2, 4); motif = [r(0, 9) for _ in range(p)]; k = r(1, 5)
        n = max(n, 3 * p); s = [motif[i % p] + k * (i // p) for i in range(n + 1)]
    elif fam == "trib_like":
        s = [r(0, 3), r(0, 3), r(1, 3)]
        while len(s) < n + 1:
            s.append(s[-1] + s[-2] + s[-3])
    elif fam == "interleave3":
        starts = [r(0, 30) for _ in range(3)]; steps = [r(-4, 6) for _ in range(3)]
        n = max(n, 8); s = [starts[i % 3] + steps[i % 3] * (i // 3) for i in range(n + 1)]
    elif fam == "letters_skip":
        st, k = r(0, 25), r(1, 4)
        s = [LET[(st + k * i) % 26] for i in range(n + 1)]
    elif fam == "months_skip":
        st, k = r(0, 11), r(1, 3)
        n = min(n, 6); s = [S.MONTHS[(st + k * i) % 12] for i in range(n + 1)]
    elif fam == "named_window":
        name = rng.choice(["squares", "cubes", "triangular", "primes", "powers2"])
        K = S.KNOWN[name]; st = r(0, 8); n = min(n, 7)
        s = K[st:st + n + 1]
    elif fam == "second_order_geom":
        # differences form a geometric sequence
        a, d, q = r(0, 9), r(1, 3), rng.choice([2, 3])
        s = [a]
        for i in range(n):
            s.append(s[-1] + d * q ** i)
    elif fam.startswith("prog_"):
        return gen_prog(fam, rng)
    else:
        raise KeyError(fam)
    return s[:-1], s[-1]


def rand_expr(rng, size, ops):
    if size <= 1:
        return rng.choice(["a1", "a2", "a1", "a2", "n", str(rng.randint(1, 5))])
    op = rng.choice(ops)
    ls = rng.randint(1, size - 2) if size > 2 else 1
    return f"{op}({rand_expr(rng, ls, ops)},{rand_expr(rng, max(1, size - 1 - ls), ops)})"


def gen_prog(fam, rng):
    from icl.sequences import _compile
    ops = {"prog_small": ["+", "-", "*"], "prog_mod": ["+", "-", "*", "%", "//", "max", "min", "absdiff"],
           "prog_big": ["+", "-", "*"]}[fam]
    for _ in range(1000):
        size = {"prog_small": rng.choice([3, 5]), "prog_mod": rng.choice([5, 7]), "prog_big": rng.choice([9, 11])}[fam]
        e = rand_expr(rng, size, ops)
        if fam == "prog_mod" and not any(o + "(" in e for o in ("%", "//", "max", "min", "absdiff")):
            continue
        if "a1" not in e and "a2" not in e:
            continue
        ev = _compile(e)
        seq = [rng.randint(0, 5), rng.randint(1, 6), rng.randint(1, 9)]
        ok = True
        n = rng.randint(8, 10)
        while len(seq) < n + 1:
            try:
                v = ev(seq, len(seq))
            except Exception:
                v = None
            if v is None or abs(v) > 10 ** 6:
                ok = False
                break
            seq.append(int(v))
        if ok and len(set(seq[3:])) >= 4 and len(set(seq[-4:])) >= 2:
            return seq[:-1], seq[-1]
    raise RuntimeError("no program")


TUNE = ["arith", "geom", "period", "period_letters", "fib_like", "quad", "alt_add", "interleave2", "prog_small"]
HELD = ["cubic", "affine_rec", "motif_shift", "trib_like", "interleave3", "letters_skip", "months_skip", "named_window", "second_order_geom",
        "prog_mod", "prog_big"]

CONFIGS = {
    "exact_induction": dict(induction=True, recognition=False, fitting=False, fuzzy=False),
    "induction+fuzzy": dict(induction=True, recognition=False, fitting=False, fuzzy=True),
    "recognition": dict(induction=False, recognition=True, fitting=False, fuzzy=False),
    "fitting": dict(induction=False, recognition=False, fitting=True, fuzzy=False),
    "full": dict(induction=True, recognition=True, fitting=True, fuzzy=True),
    "full_no_fuzzy": dict(induction=True, recognition=True, fitting=True, fuzzy=False),
    "full+search": dict(induction=True, recognition=True, fitting=True, fuzzy=True, search=True),
}


def run(n=150, seed=0):
    rng = random.Random(seed)
    tasks = [(split, fam, *gen(fam, rng)) for split, fams in (("tune", TUNE), ("held", HELD)) for fam in fams for _ in range(n)]
    rows = []
    t0 = time.time()
    for split, fam, seq, gold in tasks:
        row = {"split": split, "family": fam, "len": len(seq)}
        for cname, kw in CONFIGS.items():
            P = S.default_predictors(**kw)
            r = S.predict_next(seq, P, threshold=0.0)
            row[cname] = [r.answer == gold if r.answer is not None else None, round(r.confidence, 3), r.method]
        r = S.predict_next(seq, S.default_predictors(search=True), threshold=0.0, use_check=False)
        row["full+search_no_check"] = [r.answer == gold if r.answer is not None else None, 0.0, r.method]
        rows.append(row)
    out = os.path.join(ROOT, "results", "seq_rows.jsonl")
    with open(out, "w") as fo:
        for r in rows:
            fo.write(json.dumps(r) + "\n")
    print(f"{len(rows)} tasks {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 150)
