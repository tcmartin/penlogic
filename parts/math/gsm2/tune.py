"""Collect answers and margins from several weight files on dev-train items that were
not used for training (dev-train[5000:]), then pick the answer rule.

usage: tune.py OUT.jsonl START END W1.json [W2.json ...]   -> per-item rows
       tune.py --pick ROWS.jsonl TARGET_PRECISION MODEL_OUT.json W1.json [W2 ...]
"""
import json
import sys

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from fractions import Fraction


def collect(out, start, end, wfiles):
    from data import load
    from solver import prepare, candidates, decide, show
    import solver as solver_mod
    from frames import solve_frame
    W = [json.load(open(f))["w"] for f in wfiles]
    rows = []
    for x in load("train")[start:end]:
        prob = prepare(x["question"])
        r = {"id": x["id"], "gold": x["answer"], "nq": len(prob["quants"]),
             "tgt": prob["target"]["dims"] is not None, "models": []}
        fr = solve_frame(prob)
        r["frame"] = None if fr is None else str(fr)
        import formal
        fv = formal.forced_value(prob)
        r["formal"] = None if fv is None else str(fv)
        for w in W:
            c = candidates(prob, w)
            ans, margin, top = decide(c or [])
            van, vmargin, vtop = solver_mod.decide_verified(c or [], prob)
            r["models"].append({"pred": None if ans is None else str(ans),
                                "margin": None if margin is None else min(margin, 1e9),
                                "nvals": len({cd[1].val for cd in c}) if c else 0,
                                "expr": show(top[1]) if top else None,
                                "vpred": None if van is None else str(van),
                                "vmargin": None if vmargin is None else min(vmargin, 1e9),
                                "vexpr": show(vtop[1]) if vtop else None})
        rows.append(r)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def rule_answer(r, thr, agree):
    ms = r["models"] if agree else r["models"][:1]
    preds = {m["pred"] for m in ms}
    if len(preds) != 1 or None in preds:
        return None
    if min(m["margin"] for m in ms) < thr:
        return None
    return ms[0]["pred"]


def curve(rows, agree):
    pts = []
    margins = sorted({min(m["margin"] for m in (r["models"] if agree else r["models"][:1]) if m["margin"] is not None)
                      for r in rows if r["models"][0]["margin"] is not None})
    for t in margins:
        a = c = 0
        for r in rows:
            p = rule_answer(r, t, agree)
            if p is not None:
                a += 1
                c += Fraction(p) == Fraction(r["gold"])
        if a:
            pts.append((t, a, c))
    return pts


if __name__ == "__main__":
    if sys.argv[1] == "--pick":
        rows = [json.loads(l) for l in open(sys.argv[2])]
        target = float(sys.argv[3])
        n = len(rows)
        best = None
        for agree in (False, True):
            pts = curve(rows, agree)
            print("agree=%s" % agree)
            for t, a, c in pts[::max(1, len(pts) // 25)]:
                print("   margin>=%8.2f answered %4d correct %4d precision %.2f accuracy %.3f" % (t, a, c, c / a, c / n))
            ok = [(c, a, t) for t, a, c in pts if c / a >= target and a >= 10]
            if ok:
                c, a, t = max(ok)
                print("  best at precision>=%.2f: margin>=%.2f answered %d correct %d" % (target, t, a, c))
                if best is None or c > best[0]:
                    best = (c, a, t, agree)
        if best is None:
            print("no rule reaches the target precision")
            sys.exit(1)
        c, a, t, agree = best
        wfiles = sys.argv[5:]
        models = [{"file": f, "w": json.load(open(f))["w"]} for f in (wfiles if agree else wfiles[:1])]
        json.dump({"threshold": t, "agree": agree, "target_precision": target, "tune_answered": a,
                   "tune_correct": c, "tune_n": n, "models": models}, open(sys.argv[4], "w"))
        print("saved rule", sys.argv[4], "threshold", t, "agree", agree)
    else:
        collect(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:])
