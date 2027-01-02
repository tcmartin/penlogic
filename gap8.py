"""The real gap: dev tasks where no candidate fits the visible example. Categorise what their
reference programs need (dev references are training data, so reading them is allowed).

usage: python3.12 gap8.py
"""
import ast
import collections
import json
import re

import tasks

POOLS = {"mbpp": "results/pools/m7a-mbpp-dev.jsonl", "humaneval": "results/pools/m7a-he-dev.jsonl"}


def needs(code, task):
    t = ast.parse(code)
    fns = [n for n in ast.walk(t) if isinstance(n, ast.FunctionDef)]
    main = [f for f in fns if f.name == task.name] or fns
    body = main[-1]
    stmts = [n for n in ast.walk(body) if isinstance(n, ast.stmt)]
    loops = [n for n in ast.walk(body) if isinstance(n, (ast.For, ast.While))]
    nested = any(isinstance(m, (ast.For, ast.While)) for l in loops for m in ast.walk(l) if m is not l)
    calls = {n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", "") for n in ast.walk(body)
             if isinstance(n, ast.Call)}
    recursive = task.name in calls or any(f.name in calls for f in fns if f is not body)
    tags = []
    if len(fns) > 1:
        tags.append("helper function")
    if recursive:
        tags.append("recursion")
    if "re" in code and re.search(r"\bre\.", code):
        tags.append("regex")
    if nested:
        tags.append("nested loops")
    elif any(isinstance(l, ast.While) for l in loops):
        tags.append("while loop with state")
    elif loops:
        tags.append("single loop with state")
    if any(isinstance(n, ast.Dict) or (isinstance(n, ast.Call) and getattr(n.func, "id", "") in ("dict", "defaultdict", "Counter"))
           for n in ast.walk(body)):
        tags.append("dictionary building")
    if sum(isinstance(n, ast.If) for n in ast.walk(body)) >= 3:
        tags.append("3+ conditions")
    if re.search(r"math\.|\bpi\b|\*\* *0\.5|sqrt", code):
        tags.append("math formula")
    if not tags:
        tags.append("one expression" if len(stmts) <= 2 else "straight-line statements")
    return tags, len(stmts)


def main():
    out = collections.Counter()
    rows = []
    for bench, path in POOLS.items():
        pools = {json.loads(l)["task_id"]: json.loads(l) for l in open(path)}
        for t in tasks.load(bench):
            if t.split != "dev":
                continue
            p = pools.get(t.task_id)
            has = p is not None and len(p["cands"]) > 0
            if has:
                continue
            if not t.examples:
                out[(bench, "no parsed example in the prompt")] += 1
                continue
            code = t.prompt + t._reference if bench == "humaneval" else t._reference
            tags, n = needs(code, t)
            for tg in tags:
                out[(bench, tg)] += 1
            rows.append((bench, t.task_id, n, tags, t.description.split("\n")[0][:90]))
    print("dev tasks with no candidate that fits the example")
    for (b, tg), n in sorted(out.items(), key=lambda kv: (kv[0][0], -kv[1])):
        print(f"  {b:10} {tg:34} {n}")
    print()
    for r in rows:
        print(f"  {r[0]:9} {r[1]:16} stmts={r[2]:2} {', '.join(r[3]):40} {r[4]}")


if __name__ == "__main__":
    main()
