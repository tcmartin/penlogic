"""passage_state on the 420 reworded GSM8K problems. Prints counts only; never the problems.
Also chains after math-freeze-4's saved answers (downstream/results_reworded.json) and the role formaliser."""
import sys, os, json, collections
from fractions import Fraction
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from nnstruct import passage_state
import roleform as RF
rows = [json.loads(l) for l in open("/home/trevor/Projects/Research/penlogic-math/gsm2/reworded/reworded.jsonl")]
ok = lambda a, b: a is not None and abs(float(Fraction(str(a))) - float(Fraction(str(b)))) < 1e-6
C = collections.Counter()
f4p = os.path.join(HERE, "results_reworded.json")
f4 = {k: v.get("f4_raw") for k, v in json.load(open(f4p)).items()} if os.path.exists(f4p) else {}
for r in rows:
    try:
        st = passage_state(r["question"])
        q = st["question"] or {}
        a = q.get("answer") if q.get("asks") in ("quantity", "amount") else None
        ua = q.get("unchecked_answer")
    except Exception as e:
        C["error:" + type(e).__name__] += 1; a = ua = None
    C["answered"] += a is not None; C["right"] += ok(a, r["answer"])
    C["unchecked_answered"] += ua is not None; C["unchecked_right"] += ok(ua, r["answer"])
    try:
        b = RF.solve(r["question"])
        if b is not None and b < 0:
            b = None
    except Exception:
        b = None
    f = f4.get(r["id"])
    chain = f if f is not None else (b if b is not None else a)
    C["chain_answered"] += chain is not None; C["chain_right"] += ok(chain, r["answer"])
    if f is None and b is None and a is not None:
        C["new_from_passage"] += 1; C["new_from_passage_right"] += ok(a, r["answer"])
print("passage_state on %d reworded problems:" % len(rows), dict(C))
