"""Score the code-only ARC solver on development data, with a golden gate.

    python3 -S arc_eval.py run NAME [--sets arc1,arc2] [--split dev|holdout|all] [--workers 3] [--budget 20]
    python3 -S arc_eval.py gate NAME            compare a run with golden/baseline.json
    python3 -S arc_eval.py accept NAME          make the run the new baseline (only if the gate passes)
    python3 -S arc_eval.py score FOLDER N OUT   blind scoring of a sealed folder (predictions written first)

Scoring follows ARC rules: two attempts per test input; a task's score is the fraction of its
test inputs answered exactly. We also report first-attempt-only accuracy.
The holdout is a fixed 20% of task IDs (sha256(id) % 5 == 0); the same ID is in the same split
for both ARC-AGI-1 and ARC-AGI-2 training data.
"""
import hashlib, json, os, signal, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = {"arc1": Path("/home/trevor/Projects/Research/penlogic/arc-data/data/training"), "arc2": Path("/home/trevor/Projects/Research/penlogic/arc2-data/data/training")}
RUNS = Path(os.environ.get("ARC_RUNS", HERE / "arc-runs"))
BASE = RUNS / "baseline.json"


def is_holdout(tid):
    return int(hashlib.sha256(tid.encode()).hexdigest(), 16) % 5 == 0


def tasks(sets, split):
    out = []
    a1 = {p.stem for p in DATA["arc1"].glob("*.json")}
    for s in sets:
        for p in sorted(DATA[s.replace("new", "")].glob("*.json")):
            if s == "arc2new" and p.stem in a1:
                continue
            h = is_holdout(p.stem)
            if split == "all" or (split == "holdout") == h:
                out.append((s, p))
    return out


class Timeout(Exception):
    pass


def _alarm(*a):
    raise Timeout()


def _loo(d, budget):
    """Leave-one-demo-out: for each demonstration j, solve from the others and predict demo j's output."""
    from arcsolve.main import solve
    out = []
    tr = d["train"]
    for j in range(len(tr)):
        demos = [(e["input"], e["output"]) for i, e in enumerate(tr) if i != j]
        signal.setitimer(signal.ITIMER_PROF, budget * 1.5 + 5)
        try:
            att = solve(demos, [tr[j]["input"]], budget=budget, info={})[0]
        except BaseException:
            att = []
        finally:
            signal.setitimer(signal.ITIMER_PROF, 0)
        out.append(any([list(r) for r in g] == tr[j]["output"] for g in att[:2]))
    return out


def solve_file(args):
    s, path, budget = args[:3]
    loo = len(args) > 3 and args[3]
    sys.setrecursionlimit(10000)
    from arcsolve.main import solve
    d = json.loads(Path(path).read_text())
    demos = [(e["input"], e["output"]) for e in d["train"]]
    queries = [e["input"] for e in d["test"]]
    t0 = time.process_time()
    signal.signal(signal.SIGPROF, _alarm)
    signal.setitimer(signal.ITIMER_PROF, budget * 1.5 + 5)
    info = {"diag": []} if os.environ.get("ARC_DIAG") else {}
    try:
        attempts = solve(demos, queries, budget=budget, info=info)
    except Timeout:
        attempts, info = [[] for _ in queries], {"method": "timeout"}
    except Exception as e:  # a solver bug must not kill the run
        attempts, info = [[] for _ in queries], {"method": "error:" + type(e).__name__ + ":" + str(e)[:80]}
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)
    cpu = time.process_time() - t0
    res = []
    for att, e in zip(attempts, d["test"]):
        tgt = e.get("output")
        att = [[list(r) for r in g] for g in att[:2]]
        res.append([tgt is not None and len(att) > 0 and att[0] == tgt,
                    tgt is not None and any(a == tgt for a in att)])
    row = {"set": s, "id": Path(path).stem, "res": res, "cpu": round(cpu, 2),
           "method": str(info.get("method", "")), "attempts": att if False else None, "t_fam": info.get("t_fam")}
    if info.get("diag"):
        tg = [e.get("output") for e in d["test"]]
        row["diag"] = [(round(pri, 2), m, all([list(r) for r in p] == t for p, t in zip(preds, tg)))
                       for pri, m, preds in info["diag"][:30]]
    if loo and any(b for a, b in res):
        row["loo"] = _loo(d, budget)
    return row


def summarize(rows):
    out = {}
    for s in sorted({r["set"] for r in rows}):
        rs = [r for r in rows if r["set"] == s]
        p1 = sum(sum(a for a, b in r["res"]) / len(r["res"]) for r in rs)
        p2 = sum(sum(b for a, b in r["res"]) / len(r["res"]) for r in rs)
        out[s] = {"n": len(rs), "pass1": round(p1, 2), "pass2": round(p2, 2),
                  "pct2": round(100 * p2 / len(rs), 2), "cpu": round(sum(r["cpu"] for r in rs), 1),
                  "timeouts": sum(r["method"] == "timeout" for r in rs),
                  "errors": sum(r["method"].startswith("error") for r in rs)}
        if any("loo" in r for r in rs):  # task score kept only if every held-out demonstration is also predicted
            sc = lambda r: sum(b for a, b in r["res"]) / len(r["res"])
            out[s]["loo_strict"] = round(sum(sc(r) for r in rs if r.get("loo") and all(r["loo"])), 2)
            out[s]["loo_frac"] = round(sum(sc(r) * sum(r["loo"]) / len(r["loo"]) for r in rs if r.get("loo")), 2)
        if s.startswith("arc2"):  # ARC-AGI-2-only tasks (not in ARC-AGI-1 training)
            a1 = {p.stem for p in DATA["arc1"].glob("*.json")}
            new = [r for r in rs if r["id"] not in a1]
            out[s]["new_only"] = {"n": len(new), "pass2": round(sum(sum(b for a, b in r["res"]) / len(r["res"]) for r in new), 2)}
    return out


def run(name, sets, split, workers, budget, ids=None, loo=False):
    from multiprocessing import Pool
    todo = [(s, str(p), budget, loo) for s, p in tasks(sets, split)]
    if ids:
        keep = set(Path(ids).read_text().split())
        todo = [t for t in todo if f"{t[0]}:{Path(t[1]).stem}" in keep]
    RUNS.mkdir(exist_ok=True)
    t0 = time.time()
    rows = []
    with Pool(workers, maxtasksperchild=20) as pool:
        for i, r in enumerate(pool.imap_unordered(solve_file, todo, chunksize=1)):
            rows.append(r)
            if (i + 1) % 50 == 0:
                print(i + 1, "/", len(todo), round(time.time() - t0), "s", flush=True)
    rows.sort(key=lambda r: (r["set"], r["id"]))
    summ = summarize(rows)
    (RUNS / f"{name}.json").write_text(json.dumps({"split": split, "budget": budget, "summary": summ, "rows": rows}))
    print(json.dumps(summ, indent=1))
    print("wall", round(time.time() - t0), "s")


def key_scores(rows):
    return {f'{r["set"]}:{r["id"]}': sum(b for a, b in r["res"]) / len(r["res"]) for r in rows}


def gate(name, accept=False):
    cur = json.loads((RUNS / f"{name}.json").read_text())
    cs = key_scores(cur["rows"])
    print(json.dumps(cur["summary"], indent=1))
    if not BASE.exists():
        print("no baseline")
        ok = True
    else:
        base = json.loads(BASE.read_text())
        bs = key_scores(base["rows"])
        common = set(cs) & set(bs)
        lost = sorted(k for k in common if cs[k] < bs[k])
        won = sorted(k for k in common if cs[k] > bs[k])
        tot_b, tot_c = sum(bs[k] for k in common), sum(cs[k] for k in common)
        print(f"common tasks {len(common)}: baseline {tot_b:.2f} -> now {tot_c:.2f}; +{len(won)} won, -{len(lost)} lost")
        print("WON", " ".join(won))
        print("LOST", " ".join(lost))
        ok = tot_c > tot_b and not lost
    print("GATE:", "PASS" if ok else "FAIL")
    if accept:
        if not ok and "--force" not in sys.argv:
            print("not accepted")
            return
        BASE.write_text((RUNS / f"{name}.json").read_text())
        print("baseline stored")


def _predict(args):
    path, budget = args
    sys.setrecursionlimit(10000)
    from arcsolve.main import solve
    d = json.loads(Path(path).read_bytes())
    demos = [(e["input"], e["output"]) for e in d["train"]]
    queries = [e["input"] for e in d["test"]]
    signal.signal(signal.SIGPROF, _alarm)
    signal.setitimer(signal.ITIMER_PROF, budget * 1.5 + 5)
    try:
        att = solve(demos, queries, budget=budget, info={})
    except BaseException:
        att = [[] for _ in queries]
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)
    return [[[list(r) for r in g] for g in a[:2]] for a in att]


def score(folder, n, out, workers=1, budget=20.0):
    """Blind scoring: write all predictions (2 attempts per test input) before reading any answer."""
    files = sorted(Path(folder).glob("*.json"))
    assert len(files) == int(n), len(files)
    dest = Path(out)
    if dest.exists():
        raise FileExistsError(dest)
    todo = [(str(f), budget) for f in files]
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers, maxtasksperchild=20) as pool:
            preds = pool.map(_predict, todo, chunksize=1)
    else:
        preds = []
        for i, t in enumerate(todo):
            preds.append(_predict(t))
            if (i + 1) % 20 == 0:
                print("predicted", i + 1, flush=True)
    with dest.open("x") as w:
        for f, att in zip(files, preds):
            print(json.dumps({"id": f.stem, "attempts": att}, separators=(",", ":")), file=w)
    print("predictions sha256", hashlib.sha256(dest.read_bytes()).hexdigest(), flush=True)
    p1 = p2 = 0.0
    tasks_all = 0
    for f, line in zip(files, dest.read_text().splitlines()):
        att = json.loads(line)["attempts"]
        tests = json.loads(f.read_bytes())["test"]
        if "output" not in tests[0]:
            continue
        tasks_all += 1
        p1 += sum(bool(a) and a[0] == t["output"] for a, t in zip(att, tests)) / len(tests)
        p2 += sum(any(x == t["output"] for x in a) for a, t in zip(att, tests)) / len(tests)
    print(f"pass@2 {p2:.2f}/{n} = {100*p2/int(n):.2f}%   first attempt {p1:.2f}/{n} = {100*p1/int(n):.2f}%   (tasks with answers: {tasks_all})")


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    cmd = sys.argv[1]
    def opt(k, d):
        return sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
    if cmd == "run":
        run(sys.argv[2], opt("--sets", "arc1,arc2").split(","), opt("--split", "dev"), int(opt("--workers", "3")), float(opt("--budget", "20")),
            opt("--ids", None), "--loo" in sys.argv)
    elif cmd in ("gate", "accept"):
        gate(sys.argv[2], cmd == "accept")
    elif cmd == "score":
        score(sys.argv[2], sys.argv[3], sys.argv[4], int(opt("--workers", "1")), float(opt("--budget", "20")))
