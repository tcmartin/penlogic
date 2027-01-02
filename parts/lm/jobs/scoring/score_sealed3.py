import json, sys, os
from collections import Counter
sys.path.insert(0, os.getcwd())
import learn_eval, mixed_sealed3
out = [learn_eval.run_case(c) for c in mixed_sealed3.CASES]
cnt = Counter(r for r, _ in out); print("sealed3:", dict(cnt), "of", len(out))
by = {}
for c, (r, _) in zip(mixed_sealed3.CASES, out):
    k = len(c[0].split("+")); by.setdefault(k, Counter())[r] += 1
for k in sorted(by): print(f"  {k} skills:", dict(by[k]))
open(sys.argv[1], "w").write("".join(json.dumps(dict(cat=c[0], res=r, reply=t[:300])) + "\n" for c, (r, t) in zip(mixed_sealed3.CASES, out)))
