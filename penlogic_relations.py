"""Answer PenLogic's relation questions (penlogic/weights/relations.py, REL) with Glimmer's relation-head
tables and compare with PenLogic's embedding-offset method (its saved results in relations.json).
Answer = the head's best target for " a" other than " a" itself. A question counts as wrong if " a" is
not in the 12,000-token subset. Pairs that also appear in this folder's relations.py (used to pick the
heads) are scored separately, so the "new pairs" column is a clean held-out test.
Output: results_penlogic_relations.json"""
import json, sys, importlib.util
import numpy as np
from common import *
import relations as R
spec = importlib.util.spec_from_file_location("pl", "/home/trevor/Projects/Research/penlogic/weights/relations.py")
src = open("/home/trevor/Projects/Research/penlogic/weights/relations.py").read()
REL = eval(src.split("REL = ")[1].split("\n}\n")[0] + "\n}")
q, g, strs = shared_subset(12000)
qid = {int(t): s for t, s in zip(q, strs)}
HEAD = {"capital": "L40H27", "language": "L40H27", "plural": "L51H27", "past": "L47H9", "opposite": "L44H16"}
USED = {"capital": set(R.COUNTRY_CAPITAL), "language": set(R.COUNTRY_ADJ), "plural": set(), "past": set(), "opposite": set(R.ANTONYMS)}
pl = json.load(open("/home/trevor/Projects/Research/penlogic/weights/relations.json"))
out = {}
for rel, pairs in REL.items():
    t = np.load(f"tables/glimmer_head_{HEAD[rel]}.npz")
    tab = {}
    for s_, d_, z_ in zip(t["src"], t["dst"], t["z"]):
        tab.setdefault(qid[int(s_)], []).append((qid[int(d_)], float(z_)))
    res = {"new": [0, 0], "used_for_selection": [0, 0], "top5_any": [0, 0]}
    for a, b in pairs:
        key = "used_for_selection" if (a, b) in USED[rel] else "new"
        cands = [x for x, z in tab.get(" " + a, []) if x != " " + a]
        res[key][1] += 1; res["top5_any"][1] += 1
        if cands and cands[0] == " " + b: res[key][0] += 1
        if " " + b in cands: res["top5_any"][0] += 1
    best_pl = max((v[rel] for k, v in pl.items() if rel in v), key=lambda x: x[0])
    res["penlogic_best_offset_top1"] = best_pl
    out[rel] = res
    print(rel, HEAD[rel], res)
json.dump(out, open("results_penlogic_relations.json", "w"), indent=1)
