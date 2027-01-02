"""Round 7: does ridge over features learned across tasks learn grid tasks in context?

(a) Held-out training-distribution tasks (RE-ARC and BARC samples not used for the feature selection).
(b) Round-6 blind grid tasks (dev now), alone and combined with the stored freeze-5 program-search outcome.
Compared: ridge on the fixed round-6 cell features vs ridge on fixed + learned features.

  python -m bench.learnfeat_eval
"""
import os, sys, json, time, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from icl import learnfeat as L, repfit as R
from icl.compose import freeze

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_one(ex, q, learned):
    R.USE_LEARNED = learned
    ans, info = R.fit_any(ex, q)
    return ans, info.get("confidence", 0.0)


def main():
    out = {}
    # (a) held-out training-distribution tasks
    tasks = L.training_tasks(n_rearc=3, n_barc=300, seed=1, skip=20000)
    tasks = [t for i, t in enumerate(tasks) if i % 3 == 2][:250]  # RE-ARC samples 3rd draw + BARC lines after 20k
    res = collections.Counter()
    t0 = time.time()
    for name, ex in tasks:
        demo, (q, a) = ex[:3], ex[3]
        for lab, learned in (("fixed", False), ("learned", True)):
            ans, conf = run_one(demo, q, learned)
            ok = ans is not None and freeze(ans) == freeze(a)
            res[(lab, "right")] += ok
            for t in (0.2, 0.3, 0.5):
                if conf >= t:
                    res[(lab, f"answered@{t}")] += 1
                    res[(lab, f"right@{t}")] += ok
        res["n"] += 1
    out["heldout_training_tasks"] = {f"{k[0]}:{k[1]}" if isinstance(k, tuple) else k: v for k, v in res.items()}
    print("held-out training tasks", dict(out["heldout_training_tasks"]), round(time.time() - t0), flush=True)
    # (b) round-6 blind grids (dev now) + stored freeze-5 outcomes
    T = {json.loads(l)["id"]: json.loads(l) for l in open("/home/trevor/Projects/Research/nonneural-icl-blind/round6/tasks.jsonl")}
    P = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(ROOT, "results", "blind_r6_cand6.jsonl"))}
    rows = []
    for i, t in T.items():
        if t["skill"] != "grids":
            continue
        rec = {"id": i, "family": t["family"], "prog": P[i]["outcome"], "prog_answer": P[i].get("answer")}
        for lab, learned in (("fixed", False), ("learned", True)):
            ans, conf = run_one(t["examples"], t["query"], learned)
            rec[lab] = {"ok": None if ans is None else freeze(ans) == freeze(t["answer"]), "conf": conf,
                        "agree": ans is not None and P[i].get("answer") is not None and freeze(ans) == freeze(P[i]["answer"])}
        rows.append(rec)
    json.dump(rows, open(os.path.join(ROOT, "results", "learnfeat_r6_grids.json"), "w"))
    n = len(rows)
    for lab in ("fixed", "learned"):
        alone = sum(1 for r in rows if r[lab]["ok"]); alone_w = sum(1 for r in rows if r[lab]["ok"] is False)
        print(f"{lab}: alone, always answering: right {alone}/{n} wrong {alone_w}")
        for t in (0.2, 0.3, 0.5):
            r_ = sum(1 for r in rows if r[lab]["ok"] and r[lab]["conf"] >= t); w_ = sum(1 for r in rows if r[lab]["ok"] is False and r[lab]["conf"] >= t)
            # combined: program answer unless refused; then representation fit above t
            cr = sum(1 for r in rows if r["prog"] == "correct") + sum(1 for r in rows if r["prog"] == "refused" and r[lab]["ok"] and r[lab]["conf"] >= t)
            cw = sum(1 for r in rows if r["prog"] == "wrong") + sum(1 for r in rows if r["prog"] == "refused" and r[lab]["ok"] is False and r[lab]["conf"] >= t)
            print(f"   conf>={t}: alone right {r_} wrong {w_} | combined with programs: right {cr} wrong {cw} (programs alone: "
                  f"{sum(1 for r in rows if r['prog'] == 'correct')} / {sum(1 for r in rows if r['prog'] == 'wrong')})")
        ag = [r for r in rows if r[lab]["agree"]]
        print(f"   agrees with the program answer on {len(ag)} tasks; program right on {sum(r['prog'] == 'correct' for r in ag)} of them")


if __name__ == "__main__":
    main()
