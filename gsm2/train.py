"""Averaged perceptron for the plan search, trained on dev-train only.

Two kinds of updates:
  * inside the search: when the best node of a subset is not a value that occurs in the
    worked solution, but a lower-ranked node is, move weights toward that node;
  * at the end: when the best complete plan has the wrong final value but another plan has
    the right one, move toward that plan.
usage: train.py OUT.json EPOCHS START END [INIT.json] [SHARD NSHARDS]
"""
import json, sys, time, random
sys.path.insert(0, "gsm2")
from collections import defaultdict
from fractions import Fraction
from data import load
from gold import parse_steps
from solver import prepare, candidates, all_feats

out, epochs = sys.argv[1], int(sys.argv[2])
spec = sys.argv[3]   # "train:START:END" (GSM8K dev-train) and/or generated jsonl files, joined by '+'
end = sys.argv[4]    # kept for the old call form: START END
init = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] != "-" else None
shard, nsh = (int(sys.argv[6]), int(sys.argv[7])) if len(sys.argv) > 7 else (0, 1)
def load_spec(spec, end):
    if end != "-":
        return load("train")[int(spec):int(end)]
    out = []
    for part in spec.split("+"):
        if part.startswith("train:"):
            _, a, b = part.split(":")
            out += load("train")[int(a):int(b)]
        else:
            rows = [json.loads(l) for l in open(part)]
            for k, r in enumerate(rows):
                r.setdefault("id", "%s-%06d" % (part.rsplit("/", 1)[-1], k))
            out += rows
    return out


items = load_spec(spec, end)
items = [x for i, x in enumerate(items) if i % nsh == shard]
w = defaultdict(float)
if init:
    import gzip
    w.update(json.load(gzip.open(init, "rt") if init.endswith(".gz") else open(init))["w"])
u = defaultdict(float)
c = [1]
cur = [None]

def upd(good, bad, extra_g=(), extra_b=()):
    prob = cur[0]
    for f in list(all_feats(good, prob)) + list(extra_g):
        w[f] += 1; u[f] += c[0]
    for f in list(all_feats(bad, prob)) + list(extra_b):
        w[f] -= 1; u[f] -= c[0]

from solver import decide
itemlog = open(out.replace(".json", ".items.jsonl"), "w")
for ep in range(epochs):
    if "--ordered" not in sys.argv:
        random.Random(ep).shuffle(items)
    t0 = time.time(); stats = defaultdict(int)
    for x in items:
        if "steps" in x:
            G = {Fraction(v) for v in x["steps"]} | {Fraction(x["answer"])}
        else:
            steps = parse_steps(x["solution"]) or []
            G = {r for _, r in steps} | {Fraction(x["answer"])}
        prob = prepare(x["question"])
        cur[0] = prob
        cands = candidates(prob, w, gold=G, upd=upd)
        c[0] += 1
        stats["n"] += 1
        if stats["n"] % 500 == 0:
            print("  ", dict(stats), "%.0fs" % (time.time() - t0), flush=True)
        if cands is None:
            stats["timeout"] += 1; continue
        if not cands:
            stats["nocand"] += 1; continue
        g = Fraction(x["answer"])
        good = [cd for cd in cands if cd[1].val == g]
        ans, margin, _ = decide(cands)
        itemlog.write(json.dumps({"id": x["id"], "nq": len(prob["quants"]), "reach": bool(good),
                                  "top_ok": ans == g, "margin": min(margin, 1e9),
                                  "nvals": len({cd[1].val for cd in cands})}) + "\n")
        if good:
            stats["reach"] += 1
        if cands[0][1].val == g:
            stats["top"] += 1
        elif good:
            upd(good[0][1], cands[0][1], good[0][2], cands[0][2])
    print("epoch", ep, dict(stats), "%.0fs" % (time.time() - t0), flush=True)
avg = {f: w[f] - u[f] / c[0] for f in w if abs(w[f] - u[f] / c[0]) > 1e-9}
json.dump({"w": avg}, open(out, "w"))
print("saved", out, len(avg), "weights")
