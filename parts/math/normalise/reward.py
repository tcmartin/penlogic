"""Verification as reward: normalise the reworded training problems, let the strict formaliser
read them, and reward the rules used when it forces the known answer (penalise wrong ones).
usage: reward.py DOMAIN ROUNDS"""
import sys, json, collections
sys.path.insert(0, "gsm2"); sys.path.insert(0, "normalise")
from fractions import Fraction
from solver import prepare
import formal2
import normalise as N
formal2.PATTERNS.update(["unit", "guards", "fixes"])
dom, rounds = sys.argv[1], int(sys.argv[2])
pairs = [json.loads(l) for l in open("normalise/data/gsm_pairs.jsonl")]
for rd in range(rounds):
    rew = collections.Counter(); C = collections.Counter()
    for p in pairs:
        t, conf, used = N.normalise(p["src"], dom, return_rules=True)
        raw = formal2.forced_value(prepare(p["src"]))
        fv = formal2.forced_value(prepare(t)) if used else raw
        g = Fraction(p["answer"])
        C["raw_forced"] += raw is not None; C["raw_right"] += raw == g
        C["norm_forced"] += fv is not None; C["norm_right"] += fv == g
        if used and fv is not None:
            r = 1.0 if fv == g else -1.0
            for u in used:
                rew[(tuple(u[0]), tuple(u[1]))] += r
    print("round", rd, dict(C), "rules rewarded", len(rew), flush=True)
    N.reweight(dom, rew)
    N._MODELS.clear()
