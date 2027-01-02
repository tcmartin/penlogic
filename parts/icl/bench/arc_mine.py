"""Mine grid operations from the public ARC training tasks (ARC-1 training + ARC-2 training), leak-filtered.

Every task whose grids (any train/test input) hash into penlogic/arc-sealed-input-hashes.txt is dropped.
Tasks are split by name hash into MINE and CHECK halves.

  python -m bench.arc_mine solve CONFIG   -> results/arc_<CONFIG>.jsonl  (CONFIG: base | pool | pool+prior)
  python -m bench.arc_mine mine           -> data/arc_mined.json (op costs from usage on MINE, frequent 2-step programs)

A task counts as solved when every test output is reproduced exactly from the train pairs alone.
"""
import os, sys, json, glob, hashlib, signal, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEALED = "/home/trevor/Projects/Research/penlogic/arc-sealed-input-hashes.txt"
DIRS = ["/home/trevor/Projects/Research/penlogic/arc-data/data/training", "/home/trevor/Projects/Research/penlogic/arc2-data/data/training"]
LIMIT = int(os.environ.get("ARC_LIMIT", "45"))


def tasks():
    S = set(open(SEALED).read().split())
    out, seen = {}, set()
    dropped = 0
    for d in DIRS:
        for p in sorted(glob.glob(d + "/*.json")):
            name = os.path.basename(p)[:-5]
            if name in seen:
                continue
            t = json.load(open(p))
            if any(hashlib.sha256(json.dumps(x["input"], separators=(",", ":")).encode()).hexdigest() in S for x in t["train"] + t["test"]):
                dropped += 1
                continue
            seen.add(name)
            out[name] = t
    return out, dropped


def half(name):
    return "mine" if int(hashlib.md5(name.encode()).hexdigest()[:6], 16) % 2 == 0 else "check"


_S = None


def solver(config):
    from icl import compose as C, gridops as GO
    S = C.ComposeSolver(max_depth=2, fit_depth=1, prefit=True, threshold=0.0, max_states=3000)
    if config in ("pool", "pool+prior"):
        costs = {}
        if config == "pool+prior":
            m = json.load(open(os.path.join(ROOT, "data", "arc_mined.json")))
            costs = m["costs"]
            S.add_ops(GO.as_ops(costs=costs))
            S.add_ops(mined_ops(m))
            S.ops = {k: (v[0], v[1], costs.get(k, v[2])) for k, v in S.ops.items()}
        else:
            S.add_ops(GO.as_ops())
    return S


def mined_ops(m):
    """Frequent 2-step programs become single operations (compression), so depth 2 can reach 3-4 steps."""
    from icl import compose as C, gridops as GO
    allops = dict(C.base_ops()); allops.update(GO.as_ops())
    out = {}
    for prog in m.get("macros", []):
        parts = [p.strip() for p in prog.split(" . ")]
        if not all(p in allops for p in parts):
            continue
        fns = [allops[p][1] for p in reversed(parts)]

        def f(g, fns=fns):
            for fn in fns:
                g = fn(g)
                if g is None:
                    return None
            return g
        out["macro:" + prog] = ("grid", f, 0.03)
    return out


class Timeout(BaseException):
    """Not an Exception, so the solver's own except clauses cannot swallow it."""


def _alarm(*a):
    raise Timeout


def work(args):
    name, t, config = args
    global _S
    if _S is None:
        _S = solver(config)
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(LIMIT)
    t0 = time.time()
    try:
        ex = [(p["input"], p["output"]) for p in t["train"]]
        oks, progs = [], []
        for tp in t["test"]:
            r = _S.solve(ex, tp["input"])
            oks.append(r.answer is not None and r.answer == tp["output"])
            progs.append(r.program)
        res = {"name": name, "solved": all(oks), "program": progs[0], "conf": r.confidence, "kind": r.kind,
               "cands": [c[0] for c in r.candidates[:5]]}
    except Timeout:
        res = {"name": name, "solved": False, "program": "", "timeout": True}
    except Exception as e:
        res = {"name": name, "solved": False, "program": "", "error": str(e)[:100]}
    finally:
        signal.alarm(0)
    res["half"] = half(name)
    res["secs"] = round(time.time() - t0, 1)
    return res


def solve(config, workers=3):
    T, dropped = tasks()
    print(f"{len(T)} tasks after dropping {dropped} leaked ones", flush=True)
    out = os.path.join(ROOT, "results", f"arc_{config}.jsonl")
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["name"] for l in open(out)}
    names = sorted(T, key=lambda n: hashlib.md5(n.encode()).hexdigest())[:int(os.environ.get("ARC_N", "100000"))]
    if os.environ.get("ARC_HALF"):
        names = [n for n in names if half(n) == os.environ["ARC_HALF"]]
    todo = [(n, T[n], config) for n in names if n not in done]
    with Pool(workers) as P, open(out, "a") as fo:
        for i, r in enumerate(P.imap_unordered(work, todo, chunksize=2)):
            fo.write(json.dumps(r) + "\n"); fo.flush()
            if i % 25 == 0:
                print(i, r["name"], r["solved"], r["program"], r["secs"], flush=True)
    summarize(config)


def summarize(config):
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "results", f"arc_{config}.jsonl"))]
    for h in ("mine", "check"):
        rr = [r for r in rows if r["half"] == h]
        print(f"{config:12s} {h:5s}: solved {sum(r['solved'] for r in rr)}/{len(rr)}, timeouts {sum(bool(r.get('timeout')) for r in rr)}")


def mine(config="pool"):
    from collections import Counter
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "results", f"arc_{config}.jsonl"))]
    rows = [r for r in rows if r["half"] == "mine" and r["solved"]]
    use, pairs = Counter(), Counter()
    for r in rows:
        parts = [p.strip() for p in r["program"].split(" . ")]
        for p in parts:
            use[p] += 1
        known = [p for p in parts if not p.startswith("fit:")]
        if len(known) == 2:
            pairs[" . ".join(known)] += 1
    import math
    top = math.log1p(max(use.values())) if use else 1.0
    costs = {k: round(max(0.0, 0.03 - 0.02 * math.log1p(v) / top), 4) for k, v in use.items() if not k.startswith("fit:")}
    # unused pool operations get slightly more expensive, so they only win when nothing used wins
    from icl import gridops as GO
    for k in GO.as_ops():
        costs.setdefault(k, 0.035)
    macros = [p for p, c in pairs.most_common(20)]
    json.dump({"costs": costs, "macros": macros, "solved_mine": len(rows), "usage": dict(use.most_common())},
              open(os.path.join(ROOT, "data", "arc_mined.json"), "w"), indent=1)
    print("solved on MINE:", len(rows), "ops used:", use.most_common(15), "macros:", macros)


if __name__ == "__main__":
    if sys.argv[1] == "solve":
        solve(sys.argv[2], int(os.environ.get("WORKERS", "3")))
    elif sys.argv[1] == "mine":
        mine(sys.argv[2] if len(sys.argv) > 2 else "pool")
    else:
        summarize(sys.argv[2])
