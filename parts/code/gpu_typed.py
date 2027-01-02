"""Candidates from the shared GPU service's typed search (gpud, tag gpu-freeze-1, used read-only).

`typed.search` is bottom-up enumeration with observational equivalence over 38 unary operations
on ints and lists of ints (compositions up to depth 3), batched over many tasks in one call. Here it
runs on every task with one argument whose example values are ints or lists of ints; each program it
finds is rendered as Python and checked in the sandbox like every other candidate.

usage: .venv/bin/python gpu_typed.py POOL.jsonl OUT_POOL.jsonl     (adds labelled candidates; dev/training)
"""
import json
import os
import sys

GPUD = "/home/trevor/Projects/Research/nonneural-gpu-freeze1"
R = {
    "num:neg": "(-{})", "num:abs": "abs({})", "num:square": "({0} * {0})", "num:cube": "({0} ** 3)",
    "num:double": "(2 * {})", "num:half": "({} // 2)", "num:succ": "({} + 1)", "num:pred": "({} - 1)",
    "num:digitsum": "sum(int(c) for c in str(abs({})))",
    "num:revdigits": "(int(str(abs({0}))[::-1]) * (1 if {0} >= 0 else -1))",
    "num:ndigits": "len(str(abs({})))", "num:factorial": "math.factorial({})",
    "num:isprime": "int({0} > 1 and all({0} % d for d in range(2, int({0} ** 0.5) + 1)))",
    "num:parity": "({} % 2)", "num:triangular": "({0} * ({0} + 1) // 2)",
    "list:reverse": "list({})[::-1]", "list:sort": "sorted({})", "list:sortdesc": "sorted({}, reverse=True)",
    "list:unique": "list(dict.fromkeys({}))", "list:sum": "sum({})", "list:len": "len({})",
    "list:max": "(max({0}) if {0} else 0)", "list:min": "(min({0}) if {0} else 0)",
    "list:first": "(list({0})[0] if {0} else 0)", "list:last": "(list({0})[-1] if {0} else 0)",
    "list:tail": "list({})[1:]", "list:init": "list({})[:-1]",
    "list:evens": "[v for v in {} if v % 2 == 0]", "list:odds": "[v for v in {} if v % 2 != 0]",
    "list:cumsum": "list(itertools.accumulate({}))", "list:diff": "[b - a for a, b in zip({0}, list({0})[1:])]",
    "list:map_square": "[v * v for v in {}]", "list:map_double": "[2 * v for v in {}]",
    "list:map_succ": "[v + 1 for v in {}]", "list:map_neg": "[-v for v in {}]",
    "list:count_distinct": "len(set({}))", "list:evens_pos": "list({})[0::2]", "list:odds_pos": "list({})[1::2]",
}


def render(task, program):
    e = task.params[0]
    for op in program:
        if op not in R:
            return None
        e = R[op].format(e)
    body = f"    import math, itertools\n    return {e}\n"
    if task.bench == "humaneval":
        return task.prompt.rstrip() + "\n" + body
    return f"def {task.name}({task.params[0]}):\n" + body


def _intlike(v):
    return type(v) is int or (isinstance(v, (list, tuple)) and all(type(x) is int for x in v))


def _kind(v):
    if type(v) is int:
        return 0
    if isinstance(v, (list, tuple)) and all(type(x) is int for x in v):
        return 1
    return None


def pack(tasks, M=None):
    """Client-side packing for typed.search, as in gpud/kernels/typed.py (which imports torch, so it is
    not imported here): rows of (task, role 0 example input / 1 query / 2 target, value)."""
    import numpy as np
    rows, skip = [], []
    for t, (ex, q) in enumerate(tasks):
        vals = [x for x, _ in ex] + [q]
        kinds = {_kind(v) for v in vals}
        if len(kinds) != 1 or None in kinds or any(_kind(y) is None for _, y in ex):
            skip.append(t)
            continue
        for x, _ in ex:
            rows.append((t, 0, x))
        rows.append((t, 1, q))
        for _, y in ex:
            rows.append((t, 2, y))
    if M is None:
        M = max([len(v) for _, _, v in rows if isinstance(v, (list, tuple))] + [1])
    R = len(rows)
    k = np.zeros(R, np.int64); iv = np.zeros(R, np.int64); L = np.zeros((R, M), np.int64); n = np.zeros(R, np.int64)
    rt = np.zeros(R, np.int64); rr = np.zeros(R, np.int64)
    for i, (t, role, v) in enumerate(rows):
        rt[i], rr[i] = t, role
        if isinstance(v, (list, tuple)):
            k[i] = 1
            n[i] = len(v)
            L[i, :len(v)] = v
        else:
            iv[i] = int(v)
    return [k, iv, L, n, rt, rr], skip


def search(tasks, depth=3):
    """{task index: program} for the tasks gpud can take."""
    if GPUD not in sys.path:
        sys.path.insert(0, GPUD)
    from gpud.client import GPU
    todo, idx = [], []
    for i, t in enumerate(tasks):
        if len(t.params) != 1 or not t.examples:
            continue
        ex = [(e.args[0], e.out if type(e.out) is not bool else int(e.out)) for e in t.examples]
        if not all(_intlike(x) and _intlike(y) for x, y in ex):
            continue
        todo.append((ex, ex[0][0]))
        idx.append(i)
    if not todo:
        return {}, {}
    arrays, skip = pack(todo)
    gpu = GPU("penlogic-code")
    _, info = gpu.call("typed.search", *arrays, depth=depth, info=True)
    out = {}
    for r in info["results"]:
        if r.get("reached") and r.get("program"):
            out[idx[r["task"]]] = r["program"]
    return out, {"sent": len(todo), "found": len(out), "device": info.get("device"),
                 "metrics": {k: info.get(k) for k in ("run_s", "items", "items_per_s", "peak_mb") if k in info}}


def main():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import pool
    import rank_fit
    T = rank_fit.task_index()
    recs = [json.loads(l) for l in open(sys.argv[1])]
    tasks = [T[r["key"]] for r in recs]
    progs, info = search(tasks)
    print("typed.search:", json.dumps(info), flush=True)
    new_oracle = 0
    with open(sys.argv[2], "w") as fh:
        for i, r in enumerate(recs):
            if i in progs:
                code = render(tasks[i], progs[i])
                if code and code not in {c["code"] for c in r["cands"]}:
                    ok = pool.label(tasks[i], [code])[0]
                    before = any(c.get("passed") for c in r["cands"])
                    new_oracle += ok and not before
                    r["cands"].append({"source": "gpu-typed", "expr": " . ".join(progs[i]), "code": code,
                                       "passed": ok})
            fh.write(json.dumps(r) + "\n")
    print("tasks with a typed program", len(progs), "tasks it newly gives a right program", new_oracle)


if __name__ == "__main__":
    main()
