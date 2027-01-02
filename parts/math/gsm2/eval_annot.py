"""Coverage and precision of the learned formaliser; agreement with saved search answers.
usage: eval_annot.py WEIGHTS SPLIT START END SEARCH_ROWS.jsonl OUT.jsonl"""
import sys, json, collections
sys.path.insert(0, "gsm2")
from fractions import Fraction
from data import load
from solver import prepare
import annot
w = json.load(open(sys.argv[1]))["w"] if sys.argv[1] != "-" else {}
items = load(sys.argv[2])[int(sys.argv[3]):int(sys.argv[4])]
search = {}
for l in open(sys.argv[5]):
    r = json.loads(l); search[r["id"]] = r["models"][0]["pred"]
rows = []
for x in items:
    p = prepare(x["question"])
    r = annot.solve(p, w)
    row = {"id": x["id"], "gold": x["answer"], "search": search.get(x["id"])}
    if r:
        v, sc, mg, ch, tch = r
        row.update({"formal": str(v), "score": sc, "margin": min(mg, 1e9)})
    cv = annot.solve_consensus(p, w)
    row["consensus"] = None if cv is None else str(cv)
    rows.append(row)
with open(sys.argv[6], "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
ok = lambda a, b: a is not None and b is not None and Fraction(a) == Fraction(b)
fr = [r for r in rows if r.get("formal")]
print("n", len(rows), "forced", len(fr), "right", sum(ok(r["formal"], r["gold"]) for r in fr))
ag = [r for r in fr if ok(r["formal"], r["search"])]
print("agree with search", len(ag), "right", sum(ok(r["formal"], r["gold"]) for r in ag))
cs = [r for r in rows if r.get("consensus")]
print("consensus of 3", len(cs), "right", sum(ok(r["consensus"], r["gold"]) for r in cs))
for t in (0, 1, 2, 4, 8):
    s = [r for r in fr if r["margin"] >= t]
    print("  margin>=%d forced %d right %d" % (t, len(s), sum(ok(r["formal"], r["gold"]) for r in s)))
