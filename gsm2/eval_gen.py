"""Top-plan accuracy of a weight file on generated problems, by family and level.
usage: eval_gen.py WEIGHTS FILE.jsonl [N]   (solver options from GSM2_OPTS)"""
import sys, json, collections, gzip
sys.path.insert(0, "gsm2")
from fractions import Fraction
from solver import prepare, candidates, decide
wf = sys.argv[1]
w = json.load(gzip.open(wf, "rt") if wf.endswith(".gz") else open(wf))["w"]
rows = [json.loads(l) for l in open(sys.argv[2])][:int(sys.argv[3]) if len(sys.argv) > 3 else None]
by = collections.defaultdict(lambda: [0, 0, 0])
for x in rows:
    p = prepare(x["question"])
    c = candidates(p, w)
    ans, m, top = decide(c or [])
    g = Fraction(x["answer"])
    for k in (x["family"], "L%d" % x["level"], "ALL"):
        by[k][0] += 1
        by[k][1] += ans is not None and ans == g
        by[k][2] += bool(c) and any(cd[1].val == g for cd in c)
for k in sorted(by, key=lambda k: (k != "ALL", k)):
    n, t, r = by[k]
    print("%-14s n=%4d top1=%4d (%.0f%%) reach=%4d (%.0f%%)" % (k, n, t, 100 * t / n, r, 100 * r / n))
