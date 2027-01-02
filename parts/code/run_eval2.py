"""Evaluate the round-2 solver (solve2.py) on a benchmark split.

usage: python3.12 run_eval2.py BENCH SPLIT OUT.jsonl [--budget S] [--sketch S] [--workers N] [--ids a,b]

Only the chosen program is graded on held-out splits. Use .venv/bin/python to
enable the z3 checks (the system python has no z3; the checks are then skipped).
"""
import argparse
import json
import os
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import sandbox
import tasks

_PRIOR = _RETR = None
_OPTS = {}


ROUND3 = {"PLC_MINED_PRIOR": "data/mined/prior_counts.pkl:0.02", "PLC_MINED_INDEX": "data/mined/index.pkl",
          "PLC_CODELM": "data/mined/codelm.pkl", "PLC_ALIGN": "data/mined/align.pkl"}
ROUND9 = {"PLC_MINED_PRIOR": "data/mined4/prior_counts.pkl:0.02+data/corpus6/counts_conala01.pkl:0.1",
          "PLC_MINED_INDEX": "data/corpus6/index6.pkl", "PLC_CONALA_INDEX": "data/corpus6/conala_index.pkl",
          "PLC_CODELM": "data/mined4/codelm.pkl", "PLC_ALIGN": "data/mined4/align.pkl",
          "PLC_SKETCH_LIB": "data/learned_sketches6.jsonl", "PLC_LEARNED_DOCS": "data/learned_docs6.jsonl",
          "PLC_ICL_LIB": "/home/trevor/Projects/Research/nonneural-icl-freeze4", "PLC_STMT9": "6"}
ROUND8 = {"PLC_MINED_PRIOR": "data/mined4/prior_counts.pkl:0.02+data/corpus6/counts_conala01.pkl:0.1",
          "PLC_MINED_INDEX": "data/corpus6/index6.pkl", "PLC_CONALA_INDEX": "data/corpus6/conala_index.pkl",
          "PLC_ADAPT_CORPUS": "data/corpus6/adapt_corpus.pkl",
          "PLC_CODELM": "data/mined4/codelm.pkl", "PLC_ALIGN": "data/mined4/align.pkl",
          "PLC_SKETCH_LIB": "data/learned_sketches6.jsonl", "PLC_LEARNED_DOCS": "data/learned_docs6.jsonl",
          "PLC_ICL_LIB": "/home/trevor/Projects/Research/nonneural-icl-freeze4"}
ROUND7 = {"PLC_MINED_PRIOR": "data/mined4/prior_counts.pkl:0.02+data/corpus6/counts_conala01.pkl:0.1",
          "PLC_MINED_INDEX": "data/corpus6/index6.pkl", "PLC_CONALA_INDEX": "data/corpus6/conala_index.pkl",
          "PLC_ADAPT_CORPUS": "data/corpus6/adapt_corpus.pkl",
          "PLC_CODELM": "data/mined4/codelm.pkl", "PLC_ALIGN": "data/mined4/align.pkl",
          "PLC_SKETCH_LIB": "data/learned_sketches6.jsonl", "PLC_LEARNED_DOCS": "data/learned_docs6.jsonl",
          "PLC_ICL_LIB": "/home/trevor/Projects/Research/nonneural-icl-freeze4"}
ROUND6 = {"PLC_MINED_PRIOR": "data/mined4/prior_counts.pkl:0.02+data/corpus6/counts_conala01.pkl:0.1",
          "PLC_MINED_INDEX": "data/corpus6/index6.pkl", "PLC_CONALA_INDEX": "data/corpus6/conala_index.pkl",
          "PLC_CODELM": "data/mined4/codelm.pkl", "PLC_ALIGN": "data/mined4/align.pkl",
          "PLC_SKETCH_LIB": "data/learned_sketches6.jsonl", "PLC_LEARNED_DOCS": "data/learned_docs6.jsonl",
          "PLC_ICL_LIB": "/home/trevor/Projects/Research/nonneural-icl-freeze4"}
ROUND5 = {"PLC_MINED_PRIOR": "data/mined4/prior_counts.pkl:0.02", "PLC_MINED_INDEX": "data/mined4/index.pkl",
          "PLC_CODELM": "data/mined4/codelm.pkl", "PLC_ALIGN": "data/mined4/align.pkl",
          "PLC_SKETCH_LIB": "data/learned_sketches5.jsonl", "PLC_LEARNED_DOCS": "data/learned_docs5.jsonl",
          "PLC_ICL_LIB": "/home/trevor/Projects/Research/nonneural-icl-freeze4"}
ROUND4 = {"PLC_MINED_PRIOR": "data/mined4/prior_counts.pkl:0.02", "PLC_MINED_INDEX": "data/mined4/index.pkl",
          "PLC_CODELM": "data/mined4/codelm.pkl", "PLC_ALIGN": "data/mined4/align.pkl",
          "PLC_SKETCH_LIB": "data/learned_sketches.jsonl"}


def _init(opts):
    global _PRIOR, _RETR, _OPTS
    _OPTS = opts
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    here = os.path.dirname(os.path.abspath(__file__))
    if opts.get("round3") or opts.get("round4"):
        for k, v in (ROUND4 if opts.get("round4") else ROUND3).items():
            os.environ.setdefault(k, os.path.join(here, v))
        import solve2
        solve2.WEIGHTS_FILE = os.path.join(here, "data", "rank_weights4.json" if opts.get("round4")
                                           else "rank_weights3.json")
    if opts.get("round5") or opts.get("round6") or opts.get("round7") or opts.get("round8") or opts.get("round9"):
        r6 = opts.get("round6") or opts.get("round7") or opts.get("round8") or opts.get("round9")
        for k, v in (ROUND9 if opts.get("round9") else ROUND8 if opts.get("round8") else ROUND7 if opts.get("round7")
                     else ROUND6 if r6 else ROUND5).items():
            os.environ.setdefault(k, "+".join(os.path.join(here, x) for x in v.split("+"))
                                  if not v.startswith("/") and "/" in v else v)
        import solve2
        # round 8 = round 6 plus retrieve-and-adapt candidates, with round 6's ranker and refusal model;
        # round 9 = round 6 plus statement-sequence candidates (stmt9.py), same ranker and refusal model
        tag = "7" if opts.get("round7") else ("6" if r6 else "5")
        solve2.WEIGHTS_FILE = os.path.join(here, "data", f"rank_weights{tag}.json")
        solve2.ABSTAIN_FILE = os.path.join(here, "data", f"abstain{tag}.json")
    import prior
    import retrieve
    _PRIOR = prior.Prior.load()
    _RETR = retrieve.Retriever.load()
    if any(opts.get(f"round{i}") for i in (4, 5, 6, 7, 8, 9)):
        # load every table before the memory limit is set (round 3 loaded some lazily, inside the limit)
        import rank
        import solve2
        solve2.weights()
        solve2.spec_model()
        solve2.mined_retriever()
        rank._codelm()
        rank._align()
        import learned_sketch
        learned_sketch.library()
        solve2.abstain_model()
        if os.environ.get("PLC_CONALA_INDEX"):
            import conala_retrieve
            conala_retrieve.index()
        if os.environ.get("PLC_ADAPT_CORPUS"):
            import adapt7
            adapt7.corpus()
            adapt7._P.append(_PRIOR)  # share the solver's prior (same mined counts)
        if os.environ.get("PLC_ICL_LIB"):
            import icl_fit
            icl_fit._api2()
        if os.environ.get("PLC_STMT9"):
            import stmt9
            stmt9._prior_table()
    default = (1536 << 20) if any(opts.get(f"round{i}") for i in (4, 5, 6, 7, 8, 9)) else (850 << 20)  # round 4: 1.5 GB per worker
    lim = int(os.environ.get("PLC_WORKER_MEM", default))
    resource.setrlimit(resource.RLIMIT_AS, (lim, resource.getrlimit(resource.RLIMIT_AS)[1]))


def _work(job):
    bench, tid = job
    import solve2
    task = {t.task_id: t for t in tasks.load(bench)}[tid]
    import memwatch
    memwatch.reset()
    t0, c0 = time.time(), time.process_time()
    err = None
    try:
        cands = solve2.all_candidates(task, budget=_OPTS["budget"], prior=_PRIOR, retriever=_RETR,
                                      sketch_budget=_OPTS["sketch"])
        cands.sort(key=lambda c: c["code"])  # fixed order: the dev dump reuses the behaviour record
        loo = f"{task.bench}/{task.task_id}" if task.split == "dev" else None
        best, scored = solve2.choose(task, cands, loo_key=loo)
        if _OPTS.get("second") and best is not None and solve2.flagged(best["features2"]):
            have = {c["code"] for c in cands}
            more = [c for c in solve2.second_pass(task, prior=_PRIOR, budget=_OPTS["budget"], loo_key=loo)
                    if c["code"] not in have]
            if more:
                cands = sorted(cands + more, key=lambda c: c["code"])
                best, scored = solve2.choose(task, cands, loo_key=loo, gate=True)
            rec_extra = {"second_pass": len(more)}
        else:
            rec_extra = {}
    except BaseException as e:
        import traceback
        err = traceback.format_exc()[-800:]
        if isinstance(e, MemoryError):
            memwatch.hit("fatal")
        best, scored = None, []
    rec = {"bench": bench, "task_id": tid, "split": task.split, "n_examples": len(task.examples),
           "time": round(time.time() - t0, 2), "cpu": round(time.process_time() - c0, 2), "error": err,
           "n_cands": len(scored)}
    rec.update(locals().get("rec_extra") or {})
    rec["mem_errors"] = memwatch.COUNT
    rec["mem_where"] = dict(memwatch.WHERE)
    if _OPTS.get("dump") and task.split == "dev" and scored:
        import rank_fit
        pr = _pool_dump(task, cands)
        rec["_pool"] = pr
        rec["_beh"] = {"key": pr["key"], "hash": rank_fit.pool_hash(pr["cands"]), "beh": solve2.LAST.get("beh")}
    if best is not None and solve2.abstain_model() is not None:
        order = [best] + [c for c in scored if c is not best]
        p = solve2.p_right(task, order)
        rec["p_right"] = round(p, 3) if p is not None else None
        if p is not None and p < solve2.abstain_model().get("__threshold", 2 / 3):
            rec.update(abstain=True, passed=False, refused=True, source=best["source"],
                       expr=str(best.get("expr"))[:300])
            if _OPTS.get("grade_refused"):  # dev/training only: would the refused answer have passed?
                ok, _ = sandbox.run(tasks.test_program(task, best["code"]), timeout=15)
                rec["refused_would_pass"] = ok
            return rec
    if best is None:
        rec.update(abstain=True, passed=False)
        return rec
    ok, detail = sandbox.run(tasks.test_program(task, best["code"]), timeout=15)
    rec.update(abstain=False, passed=ok, source=best["source"], expr=str(best.get("expr"))[:300],
               code=best["code"], score2=round(best["score2"], 3), features=best["features2"],
               fail=detail[-200:] if not ok else "")
    if _OPTS.get("dump") and task.split == "dev":
        rec["top"] = [{"source": c["source"], "expr": str(c.get("expr"))[:120], "score2": round(c["score2"], 3)}
                      for c in scored[:8]]
    return rec


def _pool_dump(task, scored):
    """Dev only: every candidate with its hidden-test label, in pool.py's format, so the
    ranker can be refitted and re-applied without searching again."""
    import pool
    cs = [{k: c.get(k) for k in ("source", "expr", "cost", "sim", "ref", "code", "features", "score", "edits")}
          for c in scored]
    for c, ok in zip(cs, pool.label(task, [c["code"] for c in cs])):
        c["passed"] = ok
    return {"key": f"{task.bench}/{task.task_id}", "bench": task.bench, "task_id": task.task_id,
            "split": task.split, "cands": cs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench")
    ap.add_argument("split")
    ap.add_argument("out")
    ap.add_argument("--budget", type=float, default=10)
    ap.add_argument("--sketch", type=float, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ids", default="")
    ap.add_argument("--dump", action="store_true")
    ap.add_argument("--second", action="store_true", help="search again when the verifier rejects the answer")
    ap.add_argument("--round9", action="store_true", help="round 6 plus statement-sequence candidates (stmt9.py); "
                    "round 6's ranker and refusal model")
    ap.add_argument("--round8", action="store_true", help="round 6 plus retrieve-and-adapt candidates; round 6's "
                    "ranker and refusal model (they scored best on dev)")
    ap.add_argument("--round7", action="store_true", help="round 6 plus retrieve-and-adapt candidates, "
                    "adapted verified programs, Platt recalibration on a separate split")
    ap.add_argument("--round6", action="store_true", help="round 5 plus the downloaded corpora (CoNaLa prior and "
                    "one-liners, CodeSearchNet retrieval), round-6 sketches/documents, recalibrated refusal")
    ap.add_argument("--round5", action="store_true", help="round 4 plus self-trained documents and sketches, "
                    "the ICL oracle, and refusal below a calibrated P(right) of 2/3")
    ap.add_argument("--grade-refused", action="store_true", help="dev/training only")
    ap.add_argument("--blind", default="", help="path of a blind task file (MBPP format); bench name 'blind'")
    ap.add_argument("--round4", action="store_true", help="round 3 plus the larger mined corpus, learned "
                    "sketches, tables loaded before a 1.5 GB worker limit")
    ap.add_argument("--round3", action="store_true", help="mined prior, mined retrieval, code n-gram and alignment "
                    "features, round-3 ranker weights")
    a = ap.parse_args()
    if a.blind:
        os.environ["PLC_BLIND"] = os.path.abspath(a.blind)
    ts = [t for t in tasks.load(a.bench) if t.split == a.split]
    if a.ids:
        want = set(a.ids.split(","))
        ts = [t for t in ts if t.task_id in want]
    done = {}
    if os.path.exists(a.out):
        for line in open(a.out):
            try:
                r = json.loads(line)
                done[r["task_id"]] = r
            except Exception:
                pass
    jobs = [(a.bench, t.task_id) for t in ts if t.task_id not in done]
    n = ok = ab = 0
    for r in done.values():
        n += 1
        ok += r["passed"]
        ab += r["abstain"]
    opts = {"budget": a.budget, "sketch": a.sketch, "dump": a.dump, "second": a.second, "round3": a.round3, "round4": a.round4,
            "round5": a.round5, "round6": a.round6, "round7": a.round7, "round8": a.round8, "round9": a.round9,
            "grade_refused": a.grade_refused}
    pool_fh = open(a.out.replace(".jsonl", ".pool.jsonl"), "a") if a.dump else None
    beh_fh = open(a.out.replace(".jsonl", ".pool.beh.jsonl"), "a") if a.dump else None
    with open(a.out, "a") as fh, ProcessPoolExecutor(a.workers, initializer=_init, initargs=(opts,)) as ex:
        for rec in ex.map(_work, jobs):
            p, b = rec.pop("_pool", None), rec.pop("_beh", None)
            if p and pool_fh:
                pool_fh.write(json.dumps(p) + "\n")
                pool_fh.flush()
            if b and beh_fh:
                beh_fh.write(json.dumps(b) + "\n")
                beh_fh.flush()
            n += 1
            ok += rec["passed"]
            ab += rec["abstain"]
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(f"{rec['task_id']:>16} {'PASS' if rec['passed'] else ('----' if rec['abstain'] else 'fail')}"
                  f" {rec.get('source', '')} {str(rec.get('expr', ''))[:80]}", flush=True)
    print(f"{a.bench} {a.split}: pass@1 {ok}/{n} = {ok / max(n, 1):.3f}; abstained {ab}")
    allr = [json.loads(l) for l in open(a.out)]
    right = sum(r["passed"] for r in allr)
    wrong = sum(1 for r in allr if not r["passed"] and not r["abstain"])
    print(f"right {right}, wrong {wrong}, refused {len(allr) - right - wrong}; "
          f"score right - 2*wrong = {right - 2 * wrong}")


if __name__ == "__main__":
    main()
