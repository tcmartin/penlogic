import sys, json, gzip
sys.path.insert(0, "gsm2")
from fractions import Fraction
from solver import prepare, candidates, decide, show
w = json.load(gzip.open(sys.argv[1], "rt"))["w"]
fams = sys.argv[3].split(","); k = int(sys.argv[4])
seen = {}
for l in open(sys.argv[2]):
    x = json.loads(l)
    if x["family"] not in fams or seen.get(x["family"], 0) >= k: continue
    p = prepare(x["question"]); c = candidates(p, w) or []
    ans, m, top = decide(c)
    if ans == Fraction(x["answer"]): continue
    seen[x["family"]] = seen.get(x["family"], 0) + 1
    print("#", x["family"], x["question"], "=>", x["answer"], "| pred", ans, show(top[1]) if top else None, "| tgt", p["target"]["dims"])
    print("   Q:", [(float(q["val"]), q["kind"], q["noun"], q["cls"], q["den_cls"]) for q in p["quants"]])
