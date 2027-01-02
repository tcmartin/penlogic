"""Round 9 dev measurement: statement-sequence candidates added to freeze-6's dev pools.

usage:
  python3.12 score9.py base OUT.jsonl            freeze-6 dev pools: round-7 dev pools without the adapted candidates
  python3.12 score9.py gen OUT.jsonl [--budget S] [--workers N] [--keys k1,k2] [--train]
                                                 statement candidates per dev task, labelled by the hidden tests
  python3.12 score9.py merge BASE.jsonl STMT.jsonl OUT.jsonl [--source stmt]
  python3.12 score9.py oracle POOLS.jsonl        best possible (some candidate passes) and no-candidate counts
Then: rank_fit.py beh OUT.jsonl (behaviour cache) and abstain.py score OUT.jsonl --model data/abstain6.json
--weights data/rank_weights6.json for the weighted score at 2/3 (run with run_eval2.ROUND6's environment).
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

BASE_POOL = os.path.join(HERE, "results", "pools", "m7a-dev.jsonl")
_PR = []
_OPT = {}


def set_env():
    import run_eval2
    for k, v in run_eval2.ROUND6.items():
        os.environ.setdefault(k, "+".join(os.path.join(HERE, x) for x in v.split("+")) if not v.startswith("/") else v)


def _init(opt):
    set_env()
    _OPT.update(opt)
    import prior
    _PR.append(prior.Prior.load())
    import resource
    lim = 1536 << 20
    resource.setrlimit(resource.RLIMIT_AS, (lim, resource.getrlimit(resource.RLIMIT_AS)[1]))


def _work(key):
    import rank_fit
    import pool
    import stmt9
    import memwatch
    memwatch.reset()
    t = rank_fit.task_index()[key]
    c0 = time.process_time()
    err = None
    try:
        cs = stmt9.candidates(t, _OPT["budget"], _PR[0])
    except BaseException as e:  # noqa: BLE001 - record and go on
        import traceback
        err = traceback.format_exc()[-400:]
        cs = []
        if isinstance(e, MemoryError):
            memwatch.hit("fatal")
    for c, ok in zip(cs, pool.label(t, [c["code"] for c in cs])):
        c["passed"] = ok
    return {"key": key, "bench": t.bench, "task_id": t.task_id, "split": t.split, "cands": cs,
            "cpu": round(time.process_time() - c0, 2), "error": err, "mem_errors": memwatch.COUNT}


def gen(out, budget, workers, keys):
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["key"] for l in open(out)}
    todo = [k for k in keys if k not in done]
    with open(out, "a") as fh, ProcessPoolExecutor(workers, initializer=_init, initargs=({"budget": budget},)) as ex:
        for r in ex.map(_work, todo):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(r["key"], len(r["cands"]), sum(c["passed"] for c in r["cands"]), r["cpu"],
                  (r["error"] or "").strip().split("\n")[-1][:80], flush=True)


def dev_keys():
    import tasks
    out = []
    for b in ("mbpp", "humaneval"):
        out += [f"{b}/{t.task_id}" for t in tasks.load(b) if t.split == "dev"]
    return out


def base(out):
    with open(out, "w") as fh:
        for line in open(BASE_POOL):
            r = json.loads(line)
            r["cands"] = [c for c in r["cands"] if c["source"] != "adapt"]
            fh.write(json.dumps(r) + "\n")


def merge(base_path, stmt_path, out, source="stmt", fallback=False, top=None):
    """fallback: statement candidates only where the base pool is empty; top: keep the cheapest N."""
    st = {}
    for line in open(stmt_path):
        r = json.loads(line)
        cs = sorted(r["cands"], key=lambda c: c["cost"])
        st[r["key"]] = cs[:top] if top else cs
    seen_keys = set()
    with open(out, "w") as fh:
        for line in open(base_path):
            r = json.loads(line)
            seen_keys.add(r["key"])
            have = {c["code"] for c in r["cands"]}
            if fallback and r["cands"]:
                fh.write(json.dumps(r) + "\n")
                continue
            add = [dict(c, source=source) for c in st.get(r["key"], []) if c["code"] not in have]
            r["cands"] = r["cands"] + add
            fh.write(json.dumps(r) + "\n")
        for k, cs in st.items():
            if k not in seen_keys and cs:
                b, tid = k.split("/", 1)
                fh.write(json.dumps({"key": k, "bench": b, "task_id": tid, "split": "dev",
                                     "cands": [dict(c, source=source) for c in cs]}) + "\n")


def oracle(path):
    import collections
    import tasks
    rows = {json.loads(l)["key"]: json.loads(l) for l in open(path)}
    res = collections.Counter()
    for b in ("mbpp", "humaneval"):
        for t in tasks.load(b):
            if t.split != "dev":
                continue
            r = rows.get(f"{b}/{t.task_id}")
            cs = r["cands"] if r else []
            res[(b, "tasks")] += 1
            res[(b, "with candidates")] += bool(cs)
            res[(b, "no candidate")] += not cs
            res[(b, "best possible")] += any(c.get("passed") for c in cs)
            res[(b, "stmt right")] += any(c.get("passed") and c["source"].startswith("stmt") for c in cs)
            res[(b, "only stmt right")] += any(c.get("passed") for c in cs) and not any(
                c.get("passed") for c in cs if not c["source"].startswith("stmt"))
    for k, v in sorted(res.items()):
        print(f"  {k[0]:10} {k[1]:18} {v}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--budget", type=float, default=6.0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--keys", default="")
    ap.add_argument("--keyfile", default="")
    ap.add_argument("--source", default="stmt")
    ap.add_argument("--fallback", action="store_true")
    ap.add_argument("--top", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "base":
        base(a.paths[0])
    elif a.cmd == "gen":
        keys = a.keys.split(",") if a.keys else (
            [l.strip() for l in open(a.keyfile) if l.strip()] if a.keyfile else dev_keys())
        gen(a.paths[0], a.budget, a.workers, keys)
    elif a.cmd == "merge":
        merge(a.paths[0], a.paths[1], a.paths[2], a.source, a.fallback, a.top or None)
    elif a.cmd == "oracle":
        oracle(a.paths[0])


if __name__ == "__main__":
    main()
