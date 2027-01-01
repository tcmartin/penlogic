"""Role formaliser on the 420 reworded GSM8K problems. Prints counts only; never the problems.
Also combines with math-freeze-4's saved answers when downstream/results_reworded.json exists
(downstream/results_reworded.json, written by downstream/run_math.py, which prints counts only)."""
import sys, os, json, collections
from fractions import Fraction
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import roleform as RF
rows = [json.loads(l) for l in open("/home/trevor/Projects/Research/penlogic-math/gsm2/reworded/reworded.jsonl")]
ok = lambda a, b: a is not None and Fraction(a) == Fraction(b)
C = collections.Counter()
mine = {}
for r in rows:
    try:
        v = RF.solve(r["question"])
        if v is not None and v < 0:
            v = None
    except RF.Refuse as e:
        C["refuse:" + str(e).split(":")[0]] += 1; v = None
    except Exception as e:
        C["error:" + type(e).__name__] += 1; v = None
    mine[r["id"]] = None if v is None else str(v)
    if v is None:
        continue
    C["forced"] += 1; C["right"] += ok(v, r["answer"]); C["forced_" + r["set"]] += 1; C["right_" + r["set"]] += ok(v, r["answer"])
print("role formaliser: n %d forced %d right %d" % (len(rows), C["forced"], C["right"]),
      {k: v for k, v in C.items() if k.startswith(("forced_", "right_"))})
print("refusals:", sorted(((k, v) for k, v in C.items() if k.startswith(("refuse", "error"))), key=lambda x: -x[1]))
f4p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_reworded.json")
if os.path.exists(f4p):
    f4 = {k: v.get("f4_raw") for k, v in json.load(open(f4p)).items()}
    D = collections.Counter()
    for r in rows:
        a, b = f4.get(r["id"]), mine.get(r["id"])
        gold = r["answer"]
        D["f4_answered"] += a is not None; D["f4_right"] += ok(a, gold)
        comb = a if a is not None else b
        D["comb_answered"] += comb is not None; D["comb_right"] += ok(comb, gold)
        comb2 = b if b is not None else a
        D["mine_first_answered"] += comb2 is not None; D["mine_first_right"] += ok(comb2, gold)
        if a is not None and b is not None:
            D["both"] += 1; D["agree"] += Fraction(a) == Fraction(b); D["both_f4_right"] += ok(a, gold); D["both_mine_right"] += ok(b, gold)
    print("with math-freeze-4:", dict(D))
