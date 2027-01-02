"""Mine which target reading of the question makes the story force the known answer on all
variants of a source problem. usage: mine_target.py PATTERNS VARIANTS.jsonl OUT.jsonl"""
import sys, json, collections
sys.path.insert(0, "gsm2")
from fractions import Fraction
from solver import prepare
import formal2
formal2.PATTERNS.update(sys.argv[1].split(","))
by = collections.defaultdict(list)
for l in open(sys.argv[2]):
    v = json.loads(l); by[v["orig"]].append(v)
C = collections.Counter()
with open(sys.argv[3], "w") as f:
    for o, vs in by.items():
        if len(vs) < 2: continue
        probs = [(prepare(v["question"]), Fraction(v["answer"])) for v in vs[:3]]
        good = []
        for spec in formal2.SPECS:
            formal2.TARGET[0] = spec
            ok = True
            for p, g in probs:
                p.pop("_forced", None)
                if formal2.forced_value(p) != g:
                    ok = False; break
            if ok: good.append(spec)
        formal2.TARGET[0] = None
        if good:
            C["some target works"] += 1
            f.write(json.dumps({"orig": o, "q": vs[0]["question"], "good": good}) + "\n")
        else:
            C["none"] += 1
print(dict(C))
