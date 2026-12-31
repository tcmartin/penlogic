"""Mine self-contained Python functions with docstrings from local code:
CPython's stdlib (/usr/lib/python3.12) and the site-packages of
/srv/ai/projects/ecogpt-study/.venv. Writes data/code_index.jsonl and a
contamination report (data/contamination.txt).

A function is kept when it is top-level, has a docstring, takes only
positional parameters (defaults allowed), and every free name it reads is a
builtin or one of a few stdlib modules it imports itself.
"""
import ast
import builtins
import json
import os
import re
import sys
import warnings

import tasks

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOTS = ["/usr/lib/python3.12", "/srv/ai/projects/ecogpt-study/.venv/lib/python3.12/site-packages"]
OK_MODULES = {"math", "re", "itertools", "collections", "functools", "operator", "string", "heapq",
              "bisect", "statistics", "fractions", "decimal", "cmath", "calendar", "datetime"}
BUILTINS = set(dir(builtins))


def free_names(fn):
    params = {a.arg for a in fn.args.args + fn.args.kwonlyargs}
    if fn.args.vararg:
        params.add(fn.args.vararg.arg)
    if fn.args.kwarg:
        params.add(fn.args.kwarg.arg)
    stored, loaded, imported = set(params), set(), set()
    for n in ast.walk(fn):
        if isinstance(n, ast.Name):
            (stored if isinstance(n.ctx, (ast.Store, ast.Del)) else loaded).add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n is not fn:
            stored.add(n.name)
        elif isinstance(n, ast.arg):
            stored.add(n.arg)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                imported.add((a.asname or a.name).split(".")[0])
        elif isinstance(n, ast.ExceptHandler) and n.name:
            stored.add(n.name)
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            loaded.add("__global__")
    return loaded - stored - imported - BUILTINS, imported


def mine():
    out = []
    nfiles = 0
    for root in ROOTS:
        for d, dirs, files in os.walk(root):
            dirs[:] = [x for x in dirs if x not in ("test", "tests", "__pycache__", "idlelib", "lib2to3",
                                                     "site-packages", "dist-packages")]
            for f in files:
                if not f.endswith(".py"):
                    continue
                p = os.path.join(d, f)
                try:
                    src = open(p, encoding="utf-8").read()
                    if len(src) > 2_000_000:
                        continue
                    tree = ast.parse(src)
                except Exception:
                    continue
                nfiles += 1
                for fn in tree.body:
                    if not isinstance(fn, ast.FunctionDef) or fn.decorator_list:
                        continue
                    doc = ast.get_docstring(fn)
                    if not doc or fn.args.kwonlyargs or fn.args.vararg or fn.args.kwarg:
                        continue
                    if fn.name.startswith("_") or len(fn.args.args) == 0 or len(fn.args.args) > 4:
                        continue
                    free, imported = free_names(fn)
                    if free or not imported <= OK_MODULES:
                        continue
                    code = ast.get_source_segment(src, fn)
                    if not code or len(code) > 4000:
                        continue
                    out.append({"path": p, "name": fn.name, "arity": len(fn.args.args),
                                "nreq": len(fn.args.args) - len(fn.args.defaults),
                                "doc": doc[:600], "code": code})
    return out, nfiles


def contamination(index):
    lines = []
    he = tasks.load("humaneval")
    mb = tasks.load("mbpp")
    names = {t.name: f"humaneval {t.task_id}" for t in he}
    names.update({t.name: f"mbpp {t.task_id}" for t in mb})
    hits = [r for r in index if r["name"] in names]
    lines.append(f"indexed functions: {len(index)}")
    lines.append(f"name collisions with benchmark function names: {len(hits)}")
    for r in hits:
        lines.append(f"  {r['name']} ({names[r['name']]}) in {r['path']}")
    # textual overlap: any benchmark description sentence (>= 8 words) inside a docstring
    def shingles(text, k=8):
        w = re.findall(r"[a-z0-9]+", text.lower())
        return {" ".join(w[i:i + k]) for i in range(len(w) - k + 1)}
    bench_sh = {}
    for t in he + mb:
        for s in shingles(t.description):
            bench_sh.setdefault(s, t.task_id)
    text_hits = []
    for r in index:
        for s in shingles(r["doc"] + " " + r["code"]):
            if s in bench_sh:
                text_hits.append((r["path"], r["name"], bench_sh[s], s))
                break
    lines.append(f"functions sharing an 8-word phrase with a benchmark description: {len(text_hits)}")
    for h in text_hits:
        lines.append(f"  {h}")
    # reference solution overlap: any canonical body line sequence (normalized, >= 40 chars)
    return lines, hits, text_hits


if __name__ == "__main__":
    idx, nfiles = mine()
    print("files parsed", nfiles, "functions kept", len(idx))
    lines, hits, text_hits = contamination(idx)
    bad = {(h[0], h[1]) for h in text_hits}
    idx = [r for r in idx if (r["path"], r["name"]) not in bad]
    lines.append(f"removed {len(bad)} functions with phrase overlap; final index {len(idx)}")
    with open(os.path.join(HERE, "data", "code_index.jsonl"), "w") as fh:
        for r in idx:
            fh.write(json.dumps(r) + "\n")
    open(os.path.join(HERE, "data", "contamination.txt"), "w").write(
        f"files parsed: {nfiles}\n" + "\n".join(lines) + "\n")
    print("\n".join(lines[:40]))
