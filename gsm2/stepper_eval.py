"""Run the step model on a set; save per-id search results (no text) and print counts.
usage: stepper_eval.py MODEL.json.gz SET START END OUT.json [swaps]
SET: train | check | test | reworded | heldout5 | heldout6 | var:<file.jsonl>"""
import sys, json, math, random, re, collections
sys.path.insert(0, "gsm2")
from fractions import Fraction
from data import load
import stepper as SP

mp, which, a, b, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
swaps = int(sys.argv[6]) if len(sys.argv) > 6 else 2
if which in ("reworded",):
    items = [json.loads(l) for l in open("gsm2/reworded/reworded.jsonl")]
elif which.startswith("heldout"):
    items = [json.loads(l) for l in open("gsm2/%s/reworded_test.jsonl" % which)]
else:
    items = load(which)
items = items[a:b]
M = SP.Model.load(mp)
PASS = SP.load_passages(which)
NUM = re.compile(r"(?<![\w.])(\$?)(\d+)(?![\w.,]\d)")


def swap(text, rnd):
    def rep(m):
        v = int(m.group(2))
        if v <= 1 or v == 100 or 1900 <= v <= 2100:
            return m.group(0)
        nv = v + rnd.choice([-1, 1]) * max(1, v // 5) if v > 3 else v + rnd.choice([1, 2])
        return m.group(1) + str(max(2, nv))
    return NUM.sub(rep, text)


def run(q, pid=None):
    P = SP.make_problem(q, passage=PASS.get(pid))
    fin = SP.beam(M, P)
    dist, logZ = SP.answer_dist(fin)
    return P, dist


res = {}
C = collections.Counter()
for x in items:
    q = x["question"]
    try:
        P, dist = run(q, x["id"])
    except Exception as e:
        C["error"] += 1
        continue
    r = {"gold": str(x["answer"])}
    if dist:
        p1, v1, F1 = dist[0]
        p2 = dist[1][0] if len(dist) > 1 else 0.0
        r.update({"pred": str(v1), "p1": p1, "p2": p2, "nans": len(dist), "steps": F1.t, "prog": [list(s) for s in F1.steps],
                  "unused": SP.unused_q(F1), "nq": P["nq"], "qtype": P["qtype"], "int": v1.denominator == 1,
                  "top_in": any(str(v) == r["gold"] or v == Fraction(x["answer"]) for _, v, _ in dist[:5])})
        cons = 0; tried = 0
        rnd = random.Random(7)
        for _ in range(swaps):
            q2 = swap(q, rnd)
            if q2 == q:
                continue
            tried += 1
            try:
                P2, d2 = run(q2)
                if d2 and d2[0][2].steps == F1.steps and P2["nq"] == P["nq"]:
                    cons += 1
            except Exception:
                pass
        r["swap_ok"], r["swap_tried"] = cons, tried
        ok = Fraction(v1) == Fraction(x["answer"])
        r["ok"] = ok
        C["answered"] += 1; C["top1_right"] += ok; C["top5_has_gold"] += r["top_in"]
    res[x["id"]] = r
json.dump(res, open(out, "w"))
print(which, a, b, "n", len(items), dict(C), flush=True)
rows = [r for r in res.values() if "pred" in r]
for th in (0.3, 0.5, 0.7, 0.8, 0.9):
    k = [r for r in rows if r["p1"] >= th and r["swap_ok"] == r["swap_tried"]]
    rt = sum(r["ok"] for r in k)
    print("  p1>=%.1f & swaps agree: answered %d right %d wrong %d score %d" % (th, len(k), rt, len(k) - rt, rt - 2 * (len(k) - rt)))
