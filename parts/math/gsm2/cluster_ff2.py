import sys, collections
sys.path.insert(0, "gsm2")
import frameform2 as F
from data import load
C = collections.Counter(); ex = collections.defaultdict(list)
for x in load("train")[int(sys.argv[1]):int(sys.argv[2])]:
    r = F.why(x["question"])
    if r.startswith("refuse unused numbers:"):
        key = r.split(":", 1)[1]
        C[key] += 1; ex[key].append(x["id"])
    elif r.startswith("refuse unhandled predicate:"):
        key = "pred:" + r.split(":", 1)[1]
        C[key] += 1; ex[key].append(x["id"])
for k, n in C.most_common(40):
    print(n, k, ex[k][:3])
