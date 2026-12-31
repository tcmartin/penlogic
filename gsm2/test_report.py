"""Summarise the test predictions: whole test set and the two halves used by math-freeze-1."""
import sys, json, hashlib
sys.path.insert(0, "gsm2")
from fractions import Fraction
from data import load
rows = {}
for f in sys.argv[1:]:
    for l in open(f):
        r = json.loads(l); rows[r["id"]] = r
items = load("test")
half = lambda q: "heldout" if hashlib.sha256(("gsm8k:" + q).encode()).digest()[0] % 2 == 1 else "dev"
for name, sel in (("all", lambda x: True), ("old dev half", lambda x: half(x["question"]) == "dev"),
                  ("old held-out half", lambda x: half(x["question"]) == "heldout")):
    xs = [x for x in items if sel(x)]
    a = sum(rows[x["id"]]["pred"] is not None for x in xs)
    c = sum(rows[x["id"]]["correct"] for x in xs)
    top = sum(rows[x["id"]]["models"][0]["pred"] is not None and Fraction(rows[x["id"]]["models"][0]["pred"]) == Fraction(x["answer"]) for x in xs)
    print("%-18s n=%4d answered=%3d correct=%3d accuracy=%.1f%% precision=%s | top plan always: %d (%.1f%%)" % (
        name, len(xs), a, c, 100 * c / len(xs), "%.1f%%" % (100 * c / a) if a else "-", top, 100 * top / len(xs)))
import collections
by = collections.defaultdict(lambda: [0, 0])
for r in rows.values():
    if r["pred"] is not None:
        by[r["how"]][0] += 1; by[r["how"]][1] += r["correct"]
for k, v in sorted(by.items()): print("  %-16s answered %4d correct %4d" % (k, v[0], v[1]))
