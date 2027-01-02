"""Train the option scorer of annot.py from mined option sets (z3-verified on variants).
usage: train_annot.py OUT.json MINED1.jsonl [MINED2 ...]"""
import sys, json, random
sys.path.insert(0, "gsm2")
from collections import defaultdict
from data import load
from solver import prepare
import annot

out, files = sys.argv[1], sys.argv[2:]
rows = [json.loads(l) for f in files for l in open(f)]
items = {x["id"]: x for x in load("train")[:5000]}
data = []
for r in rows:
    p = prepare(items[r["id"]]["question"])
    if r["acc"]:
        choice, tch = r["acc"]
        data.append((p, [tuple(c) for c in choice], tuple(tch), [([tuple(c) for c in n[0]], tuple(n[1])) for n in r["neg"]]))
    elif r["neg"]:
        data.append((p, None, None, [([tuple(c) for c in n[0]], tuple(n[1])) for n in r["neg"]]))
w = defaultdict(float); u = defaultdict(float); c = [1]
def add(fs, d):
    for x in fs:
        w[x] += d; u[x] += d * c[0]
pos = sum(1 for d in data if d[1])
print("problems with an accepted set", pos, "with negatives only", len(data) - pos)
for ep in range(12):
    random.Random(ep).shuffle(data)
    err = 0
    for p, gold, gt, negs in data:
        c[0] += 1
        if gold is None:
            # a set that forced a wrong answer: push its options down a little
            for ch, t in negs[:2]:
                for qi, o in enumerate(ch):
                    add(annot.opt_feats(p, qi, o), -0.2)
            continue
        for qi, g in enumerate(gold):
            opts = annot.number_options(p, qi, None)
            if g not in opts:
                continue
            best = max(opts, key=lambda o: sum(w.get(x, 0.0) for x in annot.opt_feats(p, qi, o)) + annot.prior(p, qi, o, opts.index(o)))
            if best != g:
                err += 1
                add(annot.opt_feats(p, qi, g), 1); add(annot.opt_feats(p, qi, best), -1)
        tops = annot.target_options(p, None, None)
        bt = max(tops, key=lambda t: sum(w.get(x, 0.0) for x in annot.target_feats(p, t)))
        if bt != gt:
            err += 1
            add(annot.target_feats(p, gt), 1); add(annot.target_feats(p, bt), -1)
        # options in sets that forced a wrong answer but are not in the accepted set
        for ch, t in negs[:2]:
            for qi, o in enumerate(ch):
                if qi < len(gold) and o != gold[qi]:
                    add(annot.opt_feats(p, qi, o), -0.2)
    print("epoch", ep, "errors", err)
avg = {k: w[k] - u[k] / c[0] for k in w if abs(w[k] - u[k] / c[0]) > 1e-9}
json.dump({"w": avg}, open(out, "w"))
print("saved", out, len(avg))
