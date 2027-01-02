"""Top-plan accuracy and reach on dev-train tune items. usage: eval_tune.py WEIGHTS START END"""
import sys, json, gzip, collections, time
sys.path.insert(0, "gsm2")
from fractions import Fraction
from data import load
from solver import prepare, candidates, decide
w = json.load(gzip.open(sys.argv[1], "rt") if sys.argv[1].endswith(".gz") else open(sys.argv[1]))["w"]
C = collections.Counter(); t = time.process_time()
for x in load("train")[int(sys.argv[2]):int(sys.argv[3])]:
    p = prepare(x["question"]); c = candidates(p, w) or []
    a, m, top = decide(c); g = Fraction(x["answer"])
    C["n"] += 1; C["top1"] += a == g; C["reach"] += any(round(cd[1].val) == g for cd in c)
print(dict(C), "cpu/item %.2f" % ((time.process_time() - t) / C["n"]))
