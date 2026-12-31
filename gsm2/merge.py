"""Average several weight files (iterative parameter mixing). usage: merge.py OUT IN1 IN2 ..."""
import json, sys
from collections import defaultdict
out, ins = sys.argv[1], sys.argv[2:]
acc = defaultdict(float)
for f in ins:
    for k, v in json.load(open(f))["w"].items():
        acc[k] += v / len(ins)
json.dump({"w": dict(acc)}, open(out, "w"))
print(out, len(acc))
