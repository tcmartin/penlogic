"""Mine option sets that make z3 force the known answer, confirmed on number-swapped variants.
usage: mine_annot.py WEIGHTS|- OUT.jsonl START END [CAP]
Each output row: source id, accepted choice and target (or none), and wrong-forcing choices."""
import sys, json, collections, time
sys.path.insert(0, "gsm2")
from fractions import Fraction
from data import load
from solver import prepare
import annot

wf, outp, a, b = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
cap = int(sys.argv[5]) if len(sys.argv) > 5 else 300
w = {} if wf == "-" else json.load(open(wf))["w"]
var = collections.defaultdict(list)
for l in open("gsm2/gen_data/var_k4.jsonl"):
    v = json.loads(l); var[v["orig"]].append(v)
C = collections.Counter(); t0 = time.time()
with open(outp, "w") as f:
    for x in load("train")[a:b]:
        vs = var.get(x["id"], [])
        if len(vs) < 2:
            C["few variants"] += 1; continue
        p = annot_prob = prepare(x["question"])
        if not annot.applicable(p):
            C["not applicable"] += 1; continue
        el, qents, allents = annot.ent_lists(p)
        sc = annot.options_scored(p, w, el, qents, allents)
        if sc is None:
            C["no options"] += 1; continue
        per, ts = sc
        gold = Fraction(x["answer"])
        vprobs = []
        for v in vs[:3]:
            vp = prepare(v["question"])
            if len(vp["quants"]) != len(p["quants"]):
                continue
            vprobs.append((vp, annot.ent_lists(vp), Fraction(v["answer"])))
        acc, neg = None, []
        for s, idx in annot.best_first(per, ts, cap):
            choice = [per[i][j][1] for i, j in enumerate(idx[:-1])]
            tch = ts[idx[-1]][1]
            try:
                S, T = annot.model(p, choice, tch, el, qents, allents)
            except annot.Bad:
                continue
            fv = annot.forced(S, T)
            if fv is None:
                continue
            if fv != gold:
                if len(neg) < 5:
                    neg.append((choice, tch))
                continue
            ok = len(vprobs) >= 2
            for vp, (vel, vqe, vall), va in vprobs:
                try:
                    S2, T2 = annot.model(vp, choice, tch, vel, vqe, vall)
                except annot.Bad:
                    ok = False; break
                if annot.forced(S2, T2) != va:
                    ok = False; break
            if ok:
                acc = (choice, tch); break
            elif len(neg) < 5:
                neg.append((choice, tch))
        C["accepted" if acc else "none"] += 1
        f.write(json.dumps({"id": x["id"], "acc": acc, "neg": neg}) + "\n")
print(dict(C), "%.0fs" % (time.time() - t0))
