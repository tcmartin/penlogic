"""Fit and evaluate the verifier ranker on candidate pools.

usage:
  python3.12 rank_fit.py beh POOL.jsonl [--workers N]        cache behaviour (sandboxed runs)
  .venv/bin/python rank_fit.py fit TRAIN_POOLS --eval DEV_POOLS [--out data/rank_weights.json]
  python3.12 rank_fit.py eval POOLS --weights data/rank_weights.json

Labels come from hidden tests on training/dev pools only. The model is a
listwise softmax (conditional logit) over each task's candidates, so it is
trained for the top-1 choice directly. An L2 penalty keeps weights small.
"""
import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import rank
import specs
import tasks

HERE = os.path.dirname(os.path.abspath(__file__))
_TASKS = None


def task_index():
    global _TASKS
    if _TASKS is None:
        _TASKS = {}
        for t in tasks.load_train():
            _TASKS[f"{t.bench}/{t.task_id}"] = t
        for b in ("mbpp", "humaneval"):
            for t in tasks.load(b):
                _TASKS[f"{t.bench}/{t.task_id}"] = t
        try:
            import synth_tasks
            for t in synth_tasks.load_all():
                _TASKS[f"{t.bench}/{t.task_id}"] = t
            for t in synth_tasks.load_all(os.path.join(HERE, "data", "mined", "tasks.jsonl")):
                _TASKS[f"{t.bench}/{t.task_id}"] = t
            for p in os.environ.get("PLC_EXTRA_TASKS", "").split(","):
                if p:
                    for t in synth_tasks.load_all(p):
                        _TASKS[f"{t.bench}/{t.task_id}"] = t
        except Exception:
            pass
    return _TASKS


def pool_hash(cands):
    return hashlib.sha1("\n\0".join(c["code"] for c in cands).encode()).hexdigest()[:16]


def beh_path(pool_path):
    return pool_path.replace(".jsonl", ".beh.jsonl")


def load_beh(pool_path):
    out = {}
    p = beh_path(pool_path)
    if os.path.exists(p):
        for line in open(p):
            try:
                r = json.loads(line)
                out[(r["key"], r["hash"])] = r["beh"]
            except Exception:
                pass
    return out


def cache_behaviour(pool_path, workers=3):
    T = task_index()
    have = load_beh(pool_path)
    todo = []
    for line in open(pool_path):
        r = json.loads(line)
        h = pool_hash(r["cands"])
        if (r["key"], h) in have or not r["cands"]:
            continue
        todo.append((r, h))

    def one(item):
        r, h = item
        t = T[r["key"]]
        return {"key": r["key"], "hash": h, "beh": rank.behaviour_record(t, r["cands"])}

    with open(beh_path(pool_path), "a") as fh, ThreadPoolExecutor(workers) as ex:
        for k, rec in enumerate(ex.map(one, todo)):
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if k % 20 == 0:
                print(f"beh {k}/{len(todo)}", flush=True)


BASE = {}
ONLY = []


def _post(feats):
    """Add the fixed base score and keep only the features being learned."""
    out = []
    for f in feats:
        g = dict(f)
        if BASE:
            g["base_score"] = rank.score(f, BASE)
        if ONLY:
            g = {k: v for k, v in g.items() if k == "base_score" or k.startswith(tuple(ONLY))}
        out.append(g)
    return out


def rows_for(pool_paths, spec_model, loo=True):
    """[(key, [feature dicts], [labels], [cands])] for every pool with a behaviour record."""
    T = task_index()
    out = []
    for pp in pool_paths.split(","):
        beh = load_beh(pp)
        for line in open(pp):
            r = json.loads(line)
            if not r["cands"]:
                out.append((r["key"], [], [], []))
                continue
            t = T[r["key"]]
            b = beh.get((r["key"], pool_hash(r["cands"])))
            pred = spec_model.predict(t, exclude_key=r["key"] if loo else None) if t.examples else {}
            feats = _post(rank.features(t, r["cands"], b, pred))
            labels = [bool(c.get("passed")) for c in r["cands"]]
            out.append((r["key"], feats, labels, r["cands"]))
    return out


GATE = False


def top1(rows, w, min_score=None):
    ok = ab = 0
    for key, feats, labels, cands in rows:
        if not feats:
            ab += 1
            continue
        sc = [rank.score(f, w) for f in feats]
        i = max(range(len(sc)), key=lambda k: sc[k])
        if GATE:
            import solve2
            good = [k for k in range(len(sc)) if not solve2.flagged(feats[k])]
            if good:
                i = max(good, key=lambda k: sc[k])
        if min_score is not None and sc[i] < min_score:
            ab += 1
            continue
        ok += labels[i]
    return ok, ab, len(rows)


OFFSET = {}  # feature -> fixed coefficient (not learned): e.g. {"old_score": 1.0}


def fit(rows, l2=0.02, iters=400, names=None):
    """Listwise softmax over each task's candidates. Features in OFFSET enter with a fixed
    coefficient, so with little evidence the model stays at that baseline ranking."""
    import numpy as np
    names = names or sorted({k for _, fs, _, _ in rows for f in fs for k in f if k not in OFFSET})
    idx = {k: i for i, k in enumerate(names)}
    groups = []
    for key, fs, ls, _ in rows:
        if not fs or not any(ls) or all(ls):
            continue
        X = np.zeros((len(fs), len(names)))
        off = np.zeros(len(fs))
        for r, f in enumerate(fs):
            for k, v in f.items():
                if k in idx:
                    X[r, idx[k]] = v
                elif k in OFFSET:
                    off[r] += OFFSET[k] * v
        y = np.array(ls, dtype=float)
        groups.append((X, y / y.sum(), off))
    # feature scaling for stable optimisation
    allX = np.vstack([g[0] for g in groups])
    sd = allX.std(0) + 1e-6
    groups = [(X / sd, y, off) for X, y, off in groups]
    w = np.zeros(len(names))
    m = np.zeros(len(names))
    v = np.zeros(len(names))
    lr = 0.05
    for it in range(iters):
        # mean negative log-likelihood per task + l2/2 |w|^2, minimised with Adam
        g = l2 * w
        loss = 0.5 * l2 * (w @ w)
        for X, y, off in groups:
            s = X @ w + off
            s = s - s.max()
            p = np.exp(s)
            p /= p.sum()
            loss -= float(y @ np.log(p + 1e-12)) / len(groups)
            g += X.T @ (p - y) / len(groups)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        mh = m / (1 - 0.9 ** (it + 1))
        vh = v / (1 - 0.999 ** (it + 1))
        w -= lr * mh / (np.sqrt(vh) + 1e-8)
    wd = {k: float(v / s) for k, v, s in zip(names, w, sd) if abs(v) > 1e-9}
    for k, c in OFFSET.items():
        wd[k] = wd.get(k, 0.0) + c
    return wd, loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("pools")
    ap.add_argument("--eval", default="")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(HERE, "data", "rank_weights.json"))
    ap.add_argument("--weights", default=os.path.join(HERE, "data", "rank_weights.json"))
    ap.add_argument("--l2", type=float, default=0.01)
    ap.add_argument("--drop", default="", help="comma list of feature prefixes to leave out")
    ap.add_argument("--offset", type=float, default=0.0, help="fixed coefficient for old_score")
    ap.add_argument("--gate", action="store_true", help="choose the best candidate that passes the hard checks")
    ap.add_argument("--base", default="", help="weights file whose score enters as a fixed offset")
    ap.add_argument("--only", default="", help="comma list of feature prefixes to learn (others dropped)")
    a = ap.parse_args()
    if a.cmd == "beh":
        for p in a.pools.split(","):
            cache_behaviour(p, a.workers)
        return
    sm = specs.SpecModel.load()
    if a.offset:
        OFFSET["old_score"] = a.offset
    global GATE
    GATE = a.gate
    if a.base:
        BASE.update(json.load(open(a.base)))
        OFFSET["base_score"] = 1.0
    if a.only:
        ONLY.extend(a.only.split(","))
    if a.cmd == "fit":
        tr = rows_for(a.pools, sm)
        if a.drop:
            pre = tuple(a.drop.split(","))
            tr = [(k, [{n: v for n, v in f.items() if not n.startswith(pre)} for f in fs], l, c)
                  for k, fs, l, c in tr]
        w, loss = fit(tr, l2=a.l2)
        print("train loss", round(loss, 4))
        for k, v in sorted(w.items(), key=lambda kv: -abs(kv[1])):
            print(f"  {k:18} {v:+.3f}")
        print("train top1 (new / old):", top1(tr, w), top1(tr, {"old_score": 1.0}))
        if a.eval:
            for ep in a.eval.split(","):
                ev = rows_for(ep, sm)
                print(ep, "top1 new", top1(ev, w), "old", top1(ev, {"old_score": 1.0}),
                      "oracle", sum(any(l) for _, _, l, _ in ev))
        if BASE:
            c = w.pop("base_score", 1.0)
            full = {k: c * v for k, v in BASE.items() if not k.startswith("__")}
            for k, v in w.items():
                full[k] = full.get(k, 0.0) + v
            w = full
        json.dump(w, open(a.out, "w"), indent=1)
    elif a.cmd == "cv":
        rows = rows_for(a.pools, sm)
        if a.drop:
            pre = tuple(a.drop.split(","))
            rows = [(k, [{n: v for n, v in f.items() if not n.startswith(pre)} for f in fs], l, c)
                    for k, fs, l, c in rows]
        import random as _r
        keys = sorted({r[0] for r in rows})
        _r.Random(0).shuffle(keys)
        fold = {k: i % 5 for i, k in enumerate(keys)}
        tot = [0, 0]
        for f in range(5):
            tr = [r for r in rows if fold[r[0]] != f]
            te = [r for r in rows if fold[r[0]] == f]
            w, _ = fit(tr, l2=a.l2)
            ok, ab, n = top1(te, w)
            tot[0] += ok
            tot[1] += n
        print("5-fold CV top1", tot, "old", top1(rows, {"old_score": 1.0}), "oracle", sum(any(l) for _, _, l, _ in rows))
    elif a.cmd == "report":
        check_report(rows_for(a.pools, sm))
    elif a.cmd == "eval":
        w = json.load(open(a.weights))
        ev = rows_for(a.pools, sm)
        print("top1 new", top1(ev, w), "old", top1(ev, {"old_score": 1.0}),
              "oracle", sum(any(l) for _, _, l, _ in ev))



CHECKS = [
    ("crashes on every generated input", lambda f: f.get("all_err", 0) == 1),
    ("crashes on >20% more inputs than the best candidate", lambda f: f.get("err_excess", 0) > 0.2 and not f.get("all_err")),
    ("same output for every input", lambda f: f.get("const", 0) == 1),
    ("yes/no task but always the same answer", lambda f: f.get("bool_const", 0) == 1),
    ("output type differs from the example", lambda f: f.get("type_bad", 0) > 0),
    ("violates a property the words predict (p>=0.85)", lambda f: f.get("spec_conf_viol", 0) >= 1),
    ("SMT counterexample to a predicted property", lambda f: f.get("smt_viol", 0) >= 1),
    ("not in the largest behaviour cluster", lambda f: "clu_top" in f and not f.get("clu_top") and not f.get("clu_tie")),
    ("fails to load / run", lambda f: f.get("loadfail", 0) == 1),
]


def check_report(rows):
    """How many wrong (and right) candidates each check flags."""
    nw = sum(1 for _, fs, ls, _ in rows for l in ls if not l)
    nr = sum(1 for _, fs, ls, _ in rows for l in ls if l)
    print(f"candidates: {nw} wrong, {nr} right")
    print(f"{'check':52} {'wrong flagged':>14} {'right flagged':>14} {'precision':>9}")
    for name, fn in CHECKS:
        w = sum(1 for _, fs, ls, _ in rows for f, l in zip(fs, ls) if not l and fn(f))
        r = sum(1 for _, fs, ls, _ in rows for f, l in zip(fs, ls) if l and fn(f))
        print(f"{name:52} {w:14d} {r:14d} {w / max(1, w + r):9.2f}")
    anyf = lambda f: any(fn(f) for n, fn in CHECKS if not n.startswith("not in the largest"))
    w = sum(1 for _, fs, ls, _ in rows for f, l in zip(fs, ls) if not l and anyf(f))
    r = sum(1 for _, fs, ls, _ in rows for f, l in zip(fs, ls) if l and anyf(f))
    print(f"{'any hard check (all but clustering)':52} {w:14d} {r:14d} {w / max(1, w + r):9.2f}")


if __name__ == "__main__":
    main()
