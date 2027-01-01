"""How often could ANY plan reach the right answer, with no beam?

Exhaustive set dynamic programming over the same leaves and unit rules as the search
(derived values, conversions, constants), keeping every distinct (value, unit, coverage)
per subset up to a cap. Compares with the beam's reach to show how much the beam loses.
usage: oracle_reach.py WEIGHTS START END   (GSM8K dev-train slice; options from GSM2_OPTS)
"""
import sys, json, gzip, collections
sys.path.insert(0, "gsm2")
from fractions import Fraction
from data import load
import solver
from solver import prepare, make_leaves, combine, candidates, _isint

CAP = 4000


def exhaustive(prob):
    leaves, n = make_leaves(prob)
    if n == 0 or n > 7:
        return None
    ALL = (1 << n) - 1
    for i, q in enumerate(prob["quants"]):
        if q["val"] == 0:
            ALL &= ~(1 << i)
    S = collections.defaultdict(dict)
    for l in leaves:
        S[l.consumed][(round(l.val, 9), l.dims, l.covered, l.mod)] = l
    nb = max(l.consumed.bit_length() for l in leaves)
    bypop = collections.defaultdict(list)
    for m in S:
        bypop[bin(m).count("1")].append(m)
    for pop in range(2, nb + 1):
        for p1 in range(1, pop // 2 + 1):
            for m1 in list(bypop[p1]):
                for m2 in list(bypop[pop - p1]):
                    if m1 & m2 or (p1 == pop - p1 and m1 > m2):
                        continue
                    out = S[m1 | m2]
                    if len(out) > CAP:
                        continue
                    for x in list(S[m1].values()):
                        for y in list(S[m2].values()):
                            for op in "+-*/":
                                for a, b in ((x, y), (y, x)) if op in "-/" else ((x, y),):
                                    r = combine(a, b, op)
                                    if r is None:
                                        continue
                                    v, d, mod = r
                                    if "nice" in solver.OPTS and not solver._iscent(v):
                                        continue
                                    key = (v, d, a.covered | b.covered, mod)
                                    if key not in out:
                                        out[key] = type("N", (), {"val": v, "dims": d, "covered": a.covered | b.covered, "mod": mod})()
                        if len(out) > CAP:
                            break
                    if (m1 | m2) not in bypop[pop]:
                        bypop[pop].append(m1 | m2)
    tdims = prob["target"]["dims"]
    vals = set()
    for m, d in S.items():
        for (v, dims, cov, mod) in d:
            if (cov & ALL) == ALL and not mod and v >= 0 and _isint(v) and (tdims is None or dims == tdims):
                vals.add(round(v))
    return vals


if __name__ == "__main__":
    w = json.load(gzip.open(sys.argv[1], "rt") if sys.argv[1].endswith(".gz") else open(sys.argv[1]))["w"]
    C = collections.Counter()
    for x in load("train")[int(sys.argv[2]):int(sys.argv[3])]:
        p = prepare(x["question"])
        g = int(Fraction(x["answer"]))
        ex = exhaustive(p)
        c = candidates(p, w) or []
        C["n"] += 1
        C["beam_reach"] += any(round(cd[1].val) == g for cd in c)
        if ex is not None:
            C["exh_reach"] += g in ex
            C["exh_nvals"] += min(len(ex), 1000)
    print(dict(C))
