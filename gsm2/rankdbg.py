"""For reachable-but-wrong items: print top wrong plan vs best right plan."""
import sys, json
sys.path.insert(0, "gsm2")
from fractions import Fraction
from data import load
from solver import prepare, candidates, show
w = json.load(open(sys.argv[1]))["w"]
for x in load("train")[int(sys.argv[2]):int(sys.argv[3])]:
    p = prepare(x["question"]); c = candidates(p, w) or []
    g = Fraction(x["answer"])
    good = [cd for cd in c if cd[1].val == g]
    if not good or c[0][1].val == g: continue
    rank = len({cd[1].val for cd in c if cd[0] > good[0][0]})
    print("#", x["id"], "gold", g, "rank", rank, "|", x["question"][:260])
    print("   top  %.1f %s = %s" % (c[0][0], show(c[0][1]), c[0][1].val))
    print("   gold %.1f %s" % (good[0][0], show(good[0][1])))
    print("   Q:", [(float(q["val"]), q["noun"]) for q in p["quants"]])
