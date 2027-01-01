"""Fuzzy induction benchmark: a sentence recurs later in a document with some words changed (synonym,
inflection, capitalisation). At a changed word, exact copying has nothing to match; a copier that matches
over representations should still continue the sentence. At fresh words (never seen before in the document)
every copy is a false alarm.

Substitution types are split: TUNE {case, plural, synonym A} sets the thresholds; HELD {past, ing, synonym B}
is reported.

  python -m bench.induction_bench [n_docs]
"""
import os, sys, json, random, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from icl import wordsets as WS
from icl import words as W
from icl.induction import FuzzyInduction

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYN = [tuple(x.split(":")) for x in """big:large small:little quick:fast begin:start end:finish happy:glad sad:unhappy
buy:purchase help:assist house:home car:automobile child:kid smart:clever rich:wealthy shut:close
angry:mad hard:difficult easy:simple street:road choose:pick gift:present error:mistake hat:cap
strong:powerful quiet:silent sick:ill talk:speak look:see shop:store movie:film jump:leap rock:stone
cup:mug dad:father mom:mother couch:sofa trash:garbage fix:repair sound:noise ask:inquire answer:reply
afraid:scared bright:shiny center:middle chance:opportunity correct:right damp:wet dirty:filthy
enough:sufficient fall:autumn famous:renowned friend:pal funny:amusing gather:collect huge:enormous
idea:notion job:work kind:nice leave:depart maybe:perhaps near:close often:frequently own:possess
part:portion quarrel:argue rapid:swift rule:regulation shout:yell tale:story tiny:minute wise:sage""".split()]


def build_pool(V):
    words = [w for w in V.words if w.isalpha() and w.islower() and V.rank[V.index[w]] < 4000 and len(w) > 2]
    return words


def make_doc(rng, pool, subs_by_type, types):
    sents = [rng.sample(pool, rng.randint(6, 9)) for _ in range(rng.randint(3, 6))]
    k = rng.randrange(len(sents))
    S = sents[k][:]
    # place substitutable words into S
    changes = []
    for _ in range(rng.choice([1, 2])):
        t = rng.choice(types)
        a, b = rng.choice(subs_by_type[t])
        j = rng.randrange(len(S) - 1)
        if any(j == c[0] for c in changes):
            continue
        S[j] = a
        changes.append((j, b, t))
    sents[k] = S
    R = S[:]
    for j, b, t in changes:
        R[j] = b
    toks = [w for s in sents for w in s + ["."]]
    start = len(toks)
    toks += R
    queries = []
    for j in range(len(R) - 1):
        t = next((c[2] for c in changes if c[0] == j), None)
        if t is None and j > 0 and any(c[0] == j - 1 for c in changes):
            t = "after_change"
        queries.append((start + j, S[j + 1], t or "exact"))
    # negative positions: fresh words that never occurred earlier
    negs = []
    seen = set()
    for i, w in enumerate(toks[:start]):
        if w not in seen and i > 0 and w != ".":
            negs.append(i)
        seen.add(w)
    return toks, queries, negs


def run(n_docs=400, seed=0):
    V = W.vectors()
    pool = build_pool(V)
    rng = random.Random(seed)
    subs = {
        "case": [(w, w.capitalize()) for w in pool if V.has(w.capitalize())],
        "plural": [(a, b) for a, b in WS.PLURAL.items() if a != b],
        "synA": SYN[::2] + [(b, a) for a, b in SYN[::2]],
        "past": [(a, b) for a, b in WS.PAST.items()],
        "ing": [(a, b) for a, b in WS.ING.items()],
        "synB": SYN[1::2] + [(b, a) for a, b in SYN[1::2]],
    }
    spaces = {"none": None, "q08": "q08", "glim": "glim", "glimout": "glimout"}
    methods = {"exact": FuzzyInduction(vec=None, case=False, stem=False, min_score=1.0)}
    for sp in spaces:
        for mc in (0.35, 0.45, 0.55, 0.65):
            vec = (lambda s: (lambda w: V.vec(s, w)))(spaces[sp]) if spaces[sp] else None
            if vec is None and mc != 0.55:
                continue
            methods[f"fuzzy[{sp},cos>{mc}]"] = FuzzyInduction(vec=vec, min_cos=mc, min_score=0.5)
    rows = []
    t0 = time.time()
    for split, types in (("tune", ["case", "plural", "synA"]), ("held", ["past", "ing", "synB"])):
        for d in range(n_docs):
            toks, queries, negs = make_doc(rng, pool, subs, types)
            for name, M in methods.items():
                for pos, gold, t in queries:
                    p = M.predict(toks[:pos + 1])
                    rows.append({"split": split, "method": name, "type": t, "ok": None if p is None else p[0] == gold,
                                 "score": None if p is None else p[1]})
                for pos in rng.sample(negs, min(5, len(negs))):
                    p = M.predict(toks[:pos + 1])
                    rows.append({"split": split, "method": name, "type": "fresh", "ok": None if p is None else False,
                                 "score": None if p is None else p[1]})
        print(split, "done", round(time.time() - t0), flush=True)
    out = os.path.join(ROOT, "results", "induction_rows.jsonl")
    with open(out, "w") as fo:
        for r in rows:
            fo.write(json.dumps(r) + "\n")
    summarize(rows)


def summarize(rows=None):
    if rows is None:
        rows = [json.loads(l) for l in open(os.path.join(ROOT, "results", "induction_rows.jsonl"))]
    from collections import defaultdict
    agg = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        k = (r["split"], r["method"], r["type"])
        agg[k][0] += 1
        agg[k][1] += r["ok"] is True
        agg[k][2] += r["ok"] is False
    methods = sorted({r["method"] for r in rows})
    types = ["exact", "after_change", "case", "plural", "synA", "past", "ing", "synB", "fresh"]
    res = {}
    print(f"{'method':24s} " + " ".join(f"{t:>12s}" for t in types) + "   (right% / wrong%; fresh = false copies)")
    for m in methods:
        cells = []
        for t in types:
            for sp in ("tune", "held"):
                a = agg.get((sp, m, t))
                if a and a[0]:
                    cells.append(f"{100 * a[1] / a[0]:5.1f}/{100 * a[2] / a[0]:4.1f}")
                    res.setdefault(m, {})[f"{sp}:{t}"] = {"n": a[0], "right": a[1] / a[0], "wrong": a[2] / a[0]}
                    break
            else:
                cells.append("-")
        print(f"{m:24s} " + " ".join(f"{c:>12s}" for c in cells))
    json.dump(res, open(os.path.join(ROOT, "results", "summary_induction.json"), "w"), indent=1)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "sum":
        summarize()
    else:
        run(int(sys.argv[1]) if len(sys.argv) > 1 else 400)
