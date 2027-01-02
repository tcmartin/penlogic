import sys, collections
sys.path.insert(0, "gsm2")
from data import load
from gold import to_program, show
from fractions import Fraction

def sig(prog, nq):
    return (nq, tuple(show(s) for s in prog))

def stats(items, lib=None):
    C = collections.Counter(); consts = collections.Counter(); nsteps = collections.Counter()
    sigs = collections.Counter(); inlib = 0; ok = 0
    for x in items:
        prob, prog = to_program(x["question"], x["solution"])
        if prog is None:
            C["noparse"] += 1; continue
        nq = len(prob["quants"])
        s = " ".join(show(p) for p in prog)
        leaves = []
        def walk(t):
            if t[0] in ("Q","R","C"): leaves.append(t)
            elif t[0]=="neg": walk(t[1])
            else: walk(t[1]); walk(t[2])
        for p in prog: walk(p)
        qs = [l[1] for l in leaves if l[0]=="Q"]
        cs = [l[1] for l in leaves if l[0]=="C"]
        for c in cs: consts[float(c)] += 1
        unusedq = nq - len(set(qs))
        C["unused_q=%d" % min(unusedq,3)] += 1
        C["nconst=%d" % min(len(cs),3)] += 1
        C["reuseQ" if len(qs) != len(set(qs)) else "noreuseQ"] += 1
        nsteps[len(prog)] += 1
        sg = sig(prog, nq); sigs[sg] += 1
        if lib is not None and sg in lib: inlib += 1
        ok += 1
    return C, consts, nsteps, sigs, inlib, ok

tr = load("train"); ck = load("check")
C, consts, nsteps, sigs, _, ok = stats(tr)
print("dev-train", len(tr), "parsed", ok); print(sorted(C.items()))
print("steps", sorted(nsteps.items()))
print("top consts", consts.most_common(30))
print("distinct sigs", len(sigs), "top", sigs.most_common(15))
C2, _, _, sigs2, inlib, ok2 = stats(ck, sigs)
print("dev-check", len(ck), "parsed", ok2, "program seen in dev-train", inlib)
