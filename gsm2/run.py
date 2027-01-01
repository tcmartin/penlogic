"""Score the gsm2 solver on dev-check or on GSM8K test.

usage: run.py MODEL.json SPLIT [START END]
MODEL.json (made by assemble.py) holds the weights of one or more models, the solver
options, and the answer rule chosen on dev-train items that were not used for training.
Predictions are written before any gold answer is read.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fractions import Fraction

import solver
from data import load
from frames import solve_frame
from chain import solve_chain
from shop import solve_shop
from story import solve_story
from products import solve_products
from parts import solve_parts
from nchain import solve_nchain
from bill import solve_bill

RULES = [("chain", solve_chain), ("shop", solve_shop), ("story", solve_story), ("products", solve_products),
         ("parts", solve_parts), ("nchain", solve_nchain), ("bill", solve_bill),
         ("frame", solve_frame)]


def rule_answers(prob):
    out = {}
    for name, fn in RULES:
        try:
            v = fn(prob)
        except Exception:
            v = None
        if v is not None:
            out[name] = str(v)
    return out
from confidence import feats as conf_feats, prob as conf_prob
from confidence2 import row_feats as lex_feats
from verify import check as verify_plan


def answer_item(question, M, models):
    prob = solver.prepare(question)
    r = {"nq": len(prob["quants"]), "tgt": prob["target"]["dims"] is not None, "models": []}
    fr = solve_frame(prob)
    r["frame"] = None if fr is None else str(fr)
    for w in models:
        c = solver.candidates(prob, w)
        if "vrank" in solver.OPTS:
            ans, margin, top = solver.decide_verified(c or [], prob)
        else:
            ans, margin, top = solver.decide(c or [])
        r["models"].append({"pred": None if ans is None else str(ans),
                            "margin": None if margin is None else min(margin, 1e9),
                            "nvals": len({cd[1].val for cd in c}) if c else 0,
                            "expr": solver.show(top[1]) if top else None})
    if r["models"][0]["expr"]:
        vf, va = verify_plan(r["models"][0]["expr"], prob)
        r["vfail"], r["vapplied"] = len(vf), va
    r["rules"] = rule_answers(prob)
    if M.get("formal2_alone"):
        import formal2
        formal2.PATTERNS.clear()
        formal2.PATTERNS.update(M["formal2_alone"])
        fv2 = formal2.forced_value(prob)
        r["formal2"] = None if fv2 is None else str(fv2)
    if M.get("formal_gate"):
        import formal
        fv = formal.forced_value(prob)
        r["formal"] = None if fv is None else str(fv)
    return decide_row(r, question, M)


def decide_row(r, question, M):
    answer, how, conf = None, None, None
    C = M["confidence"]
    fv = r.get("formal")
    if fv is not None and Fraction(fv).denominator == 1 and (
            (r["models"][0]["pred"] is not None and Fraction(r["models"][0]["pred"]) == Fraction(fv)) or
            any(Fraction(v) == Fraction(fv) for v in r["rules"].values())):
        # the story's constraints force this answer and an independent solver found it too
        answer, how = str(Fraction(fv)), "formal+" + ("search" if r["models"][0]["pred"] is not None and Fraction(r["models"][0]["pred"]) == Fraction(fv) else "rule")
    elif r["rules"]:
        if len(set(r["rules"].values())) == 1:
            answer, how = list(r["rules"].values())[0], "+".join(sorted(r["rules"]))
        else:
            how = "rules-disagree"
    elif r["models"][0]["pred"] is not None:
        if C.get("kind") == "lexical":
            m = r["models"][0]
            f = lex_feats(question, r["nq"], m["margin"], m["nvals"])
        else:
            f = conf_feats(r)
        conf = conf_prob(C["w"], f)
        agree_ok = not C.get("agree") or len({m["pred"] for m in r["models"]}) == 1
        if conf >= C["cut"] and agree_ok:
            answer, how = r["models"][0]["pred"], "search"
    if answer is None and r.get("formal2") is not None and Fraction(r["formal2"]).denominator == 1 and Fraction(r["formal2"]) >= 0:
        # the strict formaliser answers alone when everything else refused (precision set on held-out variants)
        answer, how = str(Fraction(r["formal2"])), "formal2"
    r.update({"pred": answer, "how": how, "conf": conf})
    return r


if __name__ == "__main__":
    mf, split = sys.argv[1], sys.argv[2]
    M = json.load(open(mf))
    solver.OPTS.clear()
    solver.OPTS.update(M["opts"])
    def _load(f):
        path = os.path.join(os.path.dirname(HERE), f)
        if path.endswith(".gz"):
            import gzip
            return json.load(gzip.open(path, "rt"))["w"]
        return json.load(open(path))["w"]
    models = [_load(f) for f in M["weights"]]
    items = load(split)
    if len(sys.argv) > 4:
        items = items[int(sys.argv[3]):int(sys.argv[4])]
    t0 = time.process_time()
    preds = []
    for x in items:
        r = answer_item(x["question"], M, models)
        r["id"] = x["id"]
        preds.append(r)
    cpu = time.process_time() - t0
    tag = os.path.splitext(os.path.basename(mf))[0]
    rng = "" if len(sys.argv) <= 4 else "_%s_%s" % (sys.argv[3], sys.argv[4])
    out = os.path.join(HERE, "results", "pred_%s_%s%s.jsonl" % (tag, split, rng))
    with open(out, "w") as f:
        for p in preds:
            f.write(json.dumps(p) + "\n")
    # grading happens only after all predictions are on disk
    n = len(items)
    a = c = top1 = 0
    for x, p in zip(items, preds):
        g = Fraction(x["answer"])
        p["gold"] = x["answer"]
        p["correct"] = p["pred"] is not None and Fraction(p["pred"]) == g
        a += p["pred"] is not None
        c += p["correct"]
        top1 += p["models"][0]["pred"] is not None and Fraction(p["models"][0]["pred"]) == g
    with open(out, "w") as f:
        for p in preds:
            f.write(json.dumps(p) + "\n")
    print("gsm2 %s on %s: n=%d answered=%d correct=%d accuracy=%.1f%% precision=%s | always-answer top plan: %d (%.1f%%) | cpu=%.0fs -> %s" % (
        tag, split, n, a, c, 100 * c / n, ("%.1f%%" % (100 * c / a)) if a else "-", top1, 100 * top1 / n, cpu, out))
