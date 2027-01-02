"""Build candidate pools: every candidate the solver produces for a task,
with its selection features and, for training/dev tasks only, whether it
passes the hidden tests (the label used to train the ranker).

usage: python3.12 pool.py SET OUT.jsonl [--budget S] [--workers N] [--nsearch K] [--sketch]
  SET: train | mbpp-dev | he-dev | mbpp-heldout | he-heldout
  Held-out sets are never labelled (no hidden tests are run here).
"""
import argparse
import json
import os
import resource
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

import sandbox
import tasks

HERE = os.path.dirname(os.path.abspath(__file__))
_PRIOR = _RETR = _SM = None
_OPTS = {}


def load_set(name):
    if name == "train":
        return tasks.load_train()
    if name.startswith("file:"):  # file:PATH.jsonl of generated tasks (synth_tasks format)
        import synth_tasks
        return synth_tasks.load_all(name[5:])
    if name.startswith("minedt"):
        import synth_tasks
        ts = synth_tasks.load_all(os.path.join(HERE, "data", "mined", "tasks.jsonl"))
        if ":" in name:  # minedt:a-b selects tasks a..b-1
            a, b = name.split(":", 1)[1].split("-")
            ts = ts[int(a):int(b)]
        return ts
    if name.startswith("synth"):
        import synth_tasks
        ts = synth_tasks.load_all()
        if ":" in name:  # synth:fam1,fam2 selects families by prefix
            fams = name.split(":", 1)[1].split(",")
            ts = [t for t in ts if any(t.family.startswith(f) for f in fams)]
        return ts
    bench = "mbpp" if name.startswith("mbpp") else "humaneval"
    split = name.split("-", 1)[1]
    return [t for t in tasks.load(bench) if t.split == split]


def _init(opts):
    global _PRIOR, _RETR, _OPTS
    _OPTS = opts
    lim = int(os.environ.get("PLC_WORKER_MEM", 850 << 20))
    resource.setrlimit(resource.RLIMIT_AS, (lim, resource.getrlimit(resource.RLIMIT_AS)[1]))
    import prior
    import retrieve
    _PRIOR = prior.Prior.load()
    _RETR = retrieve.Retriever.load() if not opts.get("no_retrieval") else None


def hidden_tests(task):
    if task.bench == "humaneval":
        return "\n\n" + task.hidden["test"] + f"\n\ncheck({task.hidden['entry_point']})\n"
    return "\n" + "\n".join(task.hidden["tests"]) + "\n"


def label(task, codes):
    """Pass/fail of each code on the hidden tests, one sandbox process."""
    if not codes:
        return []
    pre = "" if task.bench == "humaneval" else "\n".join(task.hidden["imports"]) + "\n"
    job = json.dumps({"cands": [pre + c for c in codes], "tests": hidden_tests(task), "secs": 2,
                      "total": 10 + 2 * len(codes)})
    with tempfile.TemporaryDirectory(prefix="pll-") as d:
        cmd = ["unshare", "-rn", sandbox.PY, "-I", os.path.join(HERE, "check_many.py")]
        try:
            p = subprocess.run(cmd, input=job, capture_output=True, text=True, cwd=d,
                               timeout=60 + 6 * len(codes), preexec_fn=sandbox._limits(30 + 2 * len(codes)),
                               env={"PATH": "/usr/bin:/bin", "HOME": d})
            stdout = p.stdout
        except subprocess.TimeoutExpired as e:
            stdout = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
    prog = stdout.split("@@START@@", 1)[-1].split("\n", 1)[0]
    res = [c == "1" for c in prog]
    return res + [False] * (len(codes) - len(res))


def _work(job):
    setname, tid = job
    import solve
    task = {t.task_id: t for t in load_set(setname)}[tid]
    c0 = time.process_time()
    err = None
    solve.HOF_SKIP = _OPTS.get("hof_skip")
    solve.FRESH_PROBES = bool(_OPTS.get("fresh"))
    acc = trust = None
    if (_OPTS.get("fit") or _OPTS.get("trust")) and task.examples:
        import fit
        import specs
        global _SM
        if _SM is None:
            _SM = specs.SpecModel.load()
        key = f"{task.bench}/{task.task_id}"
        pred = _SM.predict(task, exclude_key=key)
        acc = fit.accept_maker(pred, _OPTS["fit"]) if _OPTS["fit"] < 1 else None
        if _OPTS.get("trust") in (-1, -2):
            import rank
            trust = fit.shape_trust(rank._desc_numbers(task))
            if _OPTS["trust"] == -2:
                trust = fit.both(trust, fit.accept_maker(pred, 0.7))
        elif _OPTS.get("trust"):
            trust = fit.accept_maker(pred, _OPTS["trust"])
    try:
        cands = [] if _OPTS.get("only_sketch") else solve.candidates(
            task, budget=_OPTS["budget"], prior=_PRIOR, retriever=_RETR, nsearch=_OPTS["nsearch"],
            accept_maker=acc, trust_maker=trust)
    except Exception:
        import traceback
        err = traceback.format_exc()[-500:]
        cands = []
    if os.environ.get("PLC_ADAPT_CORPUS") and not _OPTS.get("only_sketch"):
        try:
            import adapt7
            cands += adapt7.candidates(task, exclude_key=f"{task.bench}/{task.task_id}")
        except Exception:
            pass
    if os.environ.get("PLC_CONALA_INDEX") and not _OPTS.get("only_sketch"):
        try:
            import conala_retrieve
            cands += conala_retrieve.candidates(task)
        except Exception:
            pass
    if os.environ.get("PLC_SKETCH_LIB") and not _OPTS.get("only_sketch"):
        try:
            import learned_sketch
            cands += learned_sketch.candidates(task, exclude_key=f"{task.bench}/{task.task_id}")
        except Exception:
            pass
    if _OPTS.get("mined") and not _OPTS.get("only_sketch"):
        import solve2
        mr = solve2.mined_retriever()
        if mr is not None:
            try:
                cands += mr.candidates(task)
            except Exception:
                import traceback
                err = (err or "") + traceback.format_exc()[-300:]
    if _OPTS.get("sketch"):
        try:
            import sketch
            cands += sketch.candidates(task, budget=_OPTS.get("sketch_budget", 4.0), prior=_PRIOR)
        except Exception:
            import traceback
            err = (err or "") + traceback.format_exc()[-500:]
    if os.environ.get("PLC_STMT9") and not _OPTS.get("only_sketch"):
        try:
            import stmt9
            cands += stmt9.candidates(task, float(os.environ["PLC_STMT9"]), _PRIOR)
        except Exception:
            import traceback
            err = (err or "") + traceback.format_exc()[-300:]
    seen, out = set(), []
    for c in cands:
        if c["code"] in seen:
            continue
        seen.add(c["code"])
        out.append({k: c.get(k) for k in ("source", "expr", "cost", "sim", "ref", "code", "features", "score", "edits")})
    if task.split in ("train", "dev"):
        for c, ok in zip(out, label(task, [c["code"] for c in out])):
            c["passed"] = ok
    return {"key": f"{task.bench}/{task.task_id}", "bench": task.bench, "task_id": task.task_id,
            "split": task.split, "cpu": round(time.process_time() - c0, 2), "error": err, "cands": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("out")
    ap.add_argument("--budget", type=float, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--nsearch", type=int, default=40)
    ap.add_argument("--sketch", action="store_true")
    ap.add_argument("--only-sketch", action="store_true")
    ap.add_argument("--sketch-budget", type=float, default=4.0)
    ap.add_argument("--ids", default="")
    ap.add_argument("--no-retrieval", action="store_true")
    ap.add_argument("--fit", type=float, default=0, help="in-context fitting: property threshold (0 = off)")
    ap.add_argument("--hof-skip", type=float, default=None)
    ap.add_argument("--fresh", action="store_true", help="fresh probe inputs in the search")
    ap.add_argument("--mined", action="store_true", help="add mined retrieval+edit candidates ($PLC_MINED_INDEX)")
    ap.add_argument("--trust", type=float, default=0, help="search keeps going until a solution satisfies "
                    "the properties predicted with at least this probability (0 = off)")
    ap.add_argument("--learned", default="", help="learned documents for the word prior")
    a = ap.parse_args()
    ts = load_set(a.set)
    if a.ids:
        want = set(a.ids.split(","))
        ts = [t for t in ts if t.task_id in want]
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            try:
                done.add(json.loads(line)["task_id"])
            except Exception:
                pass
    jobs = [(a.set, t.task_id) for t in ts if t.task_id not in done]
    opts = {"budget": a.budget, "nsearch": a.nsearch, "sketch": a.sketch or a.only_sketch,
            "only_sketch": a.only_sketch, "sketch_budget": a.sketch_budget, "no_retrieval": a.no_retrieval,
            "fit": a.fit if a.fit else 1.0, "hof_skip": a.hof_skip, "trust": a.trust,
            "fresh": a.fresh, "mined": a.mined}
    if a.learned:
        os.environ["PLC_LEARNED_DOCS"] = a.learned
    n = 0
    with open(a.out, "a") as fh, ProcessPoolExecutor(a.workers, initializer=_init, initargs=(opts,)) as ex:
        for rec in ex.map(_work, jobs):
            n += 1
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            npass = sum(1 for c in rec["cands"] if c.get("passed"))
            print(f"{n}/{len(jobs)} {rec['key']} cands={len(rec['cands'])} pass={npass} cpu={rec['cpu']}",
                  flush=True)


if __name__ == "__main__":
    main()
