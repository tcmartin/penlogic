"""Evaluate the solver on a benchmark split.

usage: python3.12 run_eval.py BENCH SPLIT OUT.jsonl [--budget S] [--workers N] [--ids a,b]
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import tasks
import sandbox

_PRIOR = None
_RETR = None
DUMP = False


def _init(use_prior, use_retr, dump):
    global _PRIOR, _RETR, DUMP
    DUMP = dump
    import resource
    lim = int(os.environ.get("PLC_WORKER_MEM", 850 << 20))
    resource.setrlimit(resource.RLIMIT_AS, (lim, resource.getrlimit(resource.RLIMIT_AS)[1]))
    if use_prior:
        import prior
        _PRIOR = prior.Prior.load()
    if use_retr:
        import retrieve
        _RETR = retrieve.Retriever.load()


def _work(args):
    bench, tid, budget = args
    import solve
    task = {t.task_id: t for t in tasks.load(bench)}[tid]
    t0 = time.time()
    c0 = time.process_time()
    cands = []
    try:
        cands = solve.candidates(task, budget=budget, prior=_PRIOR, retriever=_RETR)
        res = cands[0] if cands and cands[0]["score"] >= solve.WEIGHTS["min_score"] else None
    except Exception as e:  # solver bug -> abstain, but record
        import traceback
        res = None
        err = traceback.format_exc()[-600:]
    else:
        err = None
    dt = time.time() - t0
    rec = {"bench": bench, "task_id": tid, "split": task.split, "n_examples": len(task.examples),
           "time": round(dt, 2), "cpu": round(time.process_time() - c0, 2), "error": err}
    if DUMP and task.split == "dev":
        # dev only: grade every distinct candidate so selection weights can be fit
        seen, allc = set(), []
        for c in cands:
            if c["code"] in seen:
                continue
            seen.add(c["code"])
            ok, _ = sandbox.run(tasks.test_program(task, c["code"]), timeout=15)
            allc.append({"source": c["source"], "features": c["features"], "passed": ok,
                         "expr": str(c.get("expr"))[:200], "code": c["code"]})
        rec["all"] = allc
    if res is None:
        rec.update(abstain=True, passed=False)
        return rec
    ok, detail = sandbox.run(tasks.test_program(task, res["code"]), timeout=15)
    rec.update(abstain=False, passed=ok, source=res["source"], expr=res.get("expr"),
               code=res["code"], fail=detail[-200:] if not ok else "")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench")
    ap.add_argument("split")
    ap.add_argument("out")
    ap.add_argument("--budget", type=float, default=20)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--ids", default="")
    ap.add_argument("--no-prior", action="store_true")
    ap.add_argument("--no-retrieval", action="store_true")
    ap.add_argument("--dump", action="store_true", help="dev only: grade all candidates")
    a = ap.parse_args()
    global DUMP
    DUMP = a.dump
    if a.dump and a.split != "dev":
        sys.exit("--dump is only allowed on dev")
    ts = [t for t in tasks.load(a.bench) if t.split == a.split]
    if a.ids:
        want = set(a.ids.split(","))
        ts = [t for t in ts if t.task_id in want]
    jobs = [(a.bench, t.task_id, a.budget) for t in ts]
    n = ok = ab = 0
    with open(a.out, "w") as fh, ProcessPoolExecutor(
            a.workers, initializer=_init,
            initargs=(not a.no_prior, not a.no_retrieval, a.dump)) as ex:
        for rec in ex.map(_work, jobs):
            n += 1
            ok += rec["passed"]
            ab += rec["abstain"]
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(f"{rec['task_id']:>16} {'PASS' if rec['passed'] else ('----' if rec['abstain'] else 'fail')}"
                  f" {rec.get('source','')} {str(rec.get('expr',''))[:90]}", flush=True)
    print(f"{a.bench} {a.split}: pass@1 {ok}/{n} = {ok / max(n, 1):.3f}; abstained {ab}")


if __name__ == "__main__":
    main()
