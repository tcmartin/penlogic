"""Run the solver over generated tasks and record what solved what.

    python3 -S gen/selftrain.py run NAME TASKS.jsonl [--workers 2] [--budget 2]
    python3 -S gen/selftrain.py report NAME [NAME ...]

Rows are written like arc_eval runs (set = generator family), plus the generator, level, every distinct
candidate with its correctness, and the search path of the first correct candidate.
"""
import json, os, signal, sys, time
from collections import Counter, defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
RUNS = Path(os.environ.get("ARC_RUNS", HERE / "arc-runs"))


class Timeout(Exception):
    pass


def _alarm(*a):
    raise Timeout()


def solve_task(args):
    line, budget = args
    sys.setrecursionlimit(10000)
    from arcsolve.main import solve
    d = json.loads(line)
    demos = [(e["input"], e["output"]) for e in d["train"]]
    queries = [e["input"] for e in d["test"]]
    info = {"diag": []}
    t0 = time.process_time()
    signal.signal(signal.SIGPROF, _alarm)
    signal.setitimer(signal.ITIMER_PROF, budget * 1.5 + 5)
    try:
        att = solve(demos, queries, budget=budget, info=info)
    except Timeout:
        att, info = [[] for _ in queries], {"method": "timeout", "diag": []}
    except Exception as e:
        att, info = [[] for _ in queries], {"method": "error:" + type(e).__name__ + ":" + str(e)[:60], "diag": []}
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)
    res = []
    for a, e in zip(att, d["test"]):
        a = [[list(r) for r in g] for g in a[:2]]
        res.append([len(a) > 0 and a[0] == e["output"], any(x == e["output"] for x in a)])
    diag = [(round(p, 2), m, all([list(r) for r in g] == e["output"] for g, e in zip(preds, d["test"])))
            for p, m, preds in info.get("diag", [])[:20]]
    return {"set": d["family"], "id": d["id"], "gen": d["gen"], "level": d["level"], "parts": d.get("parts"), "res": res,
            "cpu": round(time.process_time() - t0, 2), "method": str(info.get("method", "")), "diag": diag}


def run(name, path, workers, budget):
    from multiprocessing import Pool
    lines = Path(path).read_text().splitlines()
    rows = []
    t0 = time.time()
    with Pool(workers, maxtasksperchild=50) as pool:
        for i, r in enumerate(pool.imap_unordered(solve_task, [(l, budget) for l in lines], chunksize=2)):
            rows.append(r)
            if (i + 1) % 100 == 0:
                print(i + 1, "/", len(lines), round(time.time() - t0), "s", flush=True)
                (RUNS / f"{name}.json").write_text(json.dumps({"budget": budget, "tasks": path, "rows": rows}))
    (RUNS / f"{name}.json").write_text(json.dumps({"budget": budget, "tasks": path, "rows": rows}))
    report([name])


def report(names):
    for name in names:
        rows = json.loads((RUNS / f"{name}.json").read_text())["rows"]
        sc = lambda r: sum(b for a, b in r["res"]) / len(r["res"])
        print(f"== {name}: {len(rows)} tasks, pass@2 {sum(map(sc, rows)):.1f} ({100*sum(map(sc, rows))/len(rows):.1f}%)")
        by = defaultdict(list)
        for r in rows:
            by[r["gen"]].append(r)
        for g in sorted(by):
            rs = by[g]
            lv = defaultdict(list)
            for r in rs:
                lv[r["level"]].append(sc(r))
            wrong = sum(1 for r in rs if r["method"] not in ("none", "") and sc(r) == 0)
            print(f"  {g:24s} {rs[0]['set']:10s} n={len(rs):4d} solved {100*sum(map(sc, rs))/len(rs):5.1f}%  by level " +
                  " ".join(f"{k}:{100*sum(v)/len(v):.0f}%" for k, v in sorted(lv.items())) + f"  answered-wrong {wrong}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    opt = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
    if cmd == "run":
        run(sys.argv[2], sys.argv[3], int(opt("--workers", "2")), float(opt("--budget", "2")))
    else:
        report(sys.argv[2:])
