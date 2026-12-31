"""Merge range prediction files and print the score. usage: combine.py OUT.jsonl IN1 IN2 ..."""
import json, sys, collections
from fractions import Fraction
rows = []
for f in sys.argv[2:]:
    rows += [json.loads(l) for l in open(f)]
with open(sys.argv[1], "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
n = len(rows); a = sum(r["pred"] is not None for r in rows); c = sum(r["correct"] for r in rows)
top = sum(r["models"][0]["pred"] is not None and Fraction(r["models"][0]["pred"]) == Fraction(r["gold"]) for r in rows)
print("n=%d answered=%d correct=%d accuracy=%.1f%% precision=%s; top plan always answered: %d (%.1f%%)" % (
    n, a, c, 100 * c / n, "%.1f%%" % (100 * c / a) if a else "-", top, 100 * top / n))
by = collections.defaultdict(lambda: [0, 0])
for r in rows:
    if r["pred"] is not None:
        by[r["how"]][0] += 1; by[r["how"]][1] += r["correct"]
for k, (a1, c1) in sorted(by.items()):
    print("  %-7s answered %4d correct %4d" % (k, a1, c1))
