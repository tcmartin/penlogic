"""One-line candidates from CoNaLa's mined intent -> snippet pairs (StackOverflow "how do I ..." answers).

Build: snippets that parse as a single Python expression with 1-3 free variable names (not builtins,
not stdlib modules), mined with probability >= 0.1, deduplicated, and dropped if the intent shares an
8-word phrase or its normalised text with MBPP, HumanEval or the blind sets (hashes, blocklist6.json).
Answer time: BM25 over the intents; each snippet of the right arity becomes a function by binding its
free names to the task's parameters in every order; stdlib modules it uses are imported; the
candidates are checked on the examples in the sandbox.

usage: .venv/bin/python -I conala_retrieve.py build OUT.pkl
"""
import ast
import itertools
import json
import math
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SRC = "/media/trevor/New Volume/datasets-nonneural/conala/conala-mined.json"
STDLIB = set(sys.stdlib_module_names)
import builtins  # noqa: E402

BUILT = set(dir(builtins))


def free_vars(expr):
    names, bound = [], set()
    for n in ast.walk(expr):
        if isinstance(n, (ast.comprehension,)):
            for t in ast.walk(n.target):
                if isinstance(t, ast.Name):
                    bound.add(t.id)
        elif isinstance(n, ast.Lambda):
            bound |= {a.arg for a in n.args.args}
    for n in ast.walk(expr):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in bound:
            if n.id in BUILT or n.id in STDLIB or n.id in names:
                continue
            names.append(n.id)
    mods = sorted({n.id for n in ast.walk(expr) if isinstance(n, ast.Name) and n.id in STDLIB})
    return names, mods


class Index:
    def __init__(self, rows):
        import prior
        self.rows = rows
        self.post = {}
        self.dl = []
        for i, r in enumerate(rows):
            ws = list(prior.words(r["intent"], ""))
            self.dl.append(len(ws))
            for w in set(ws):
                self.post.setdefault(w, []).append(i)
        self.avg = sum(self.dl) / max(1, len(rows))

    def top(self, ws, arity, k=40):
        N = len(self.rows)
        sc = {}
        for w in set(ws):
            p = self.post.get(w, [])
            if not p or len(p) > 0.2 * N:
                continue
            idf = math.log(1 + (N - len(p) + 0.5) / (len(p) + 0.5))
            for i in p:
                if len(self.rows[i]["free"]) != arity:
                    continue
                sc[i] = sc.get(i, 0.0) + idf * 2.2 / (1 + 1.2 * (0.25 + 0.75 * self.dl[i] / self.avg))
        return sorted(sc.items(), key=lambda kv: -kv[1])[:k]


def build(out):
    import corpus6
    rows, seen = [], set()
    stats = {"read": 0, "low_prob": 0, "not_expression": 0, "free_vars": 0, "dup": 0, "blocked": 0, "kept": 0}
    for line in open(SRC):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        stats["read"] += 1
        if r.get("prob", 0) < 0.1:
            stats["low_prob"] += 1
            continue
        snip = (r.get("snippet") or "").strip()
        try:
            e = ast.parse(snip, mode="eval").body
        except (SyntaxError, ValueError):
            stats["not_expression"] += 1
            continue
        if isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id == "print" and len(e.args) == 1 \
                and not e.keywords:
            e = e.args[0]  # "print(len(x) - 1)" answers with the value: keep the value
            snip = ast.unparse(e)
            stats["print_unwrapped"] = stats.get("print_unwrapped", 0) + 1
        free, mods = free_vars(e)
        if not (1 <= len(free) <= 3):
            stats["free_vars"] += 1
            continue
        key = ast.dump(e)
        if key in seen:
            stats["dup"] += 1
            continue
        seen.add(key)
        if corpus6.text_blocked("conala-retrieval", r.get("intent") or ""):
            stats["blocked"] += 1
            continue
        rows.append({"intent": r["intent"], "snippet": snip, "free": free, "mods": mods})
        stats["kept"] += 1
    idx = Index(rows)
    pickle.dump(idx, open(out, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    print(json.dumps(stats))


class _Rename(ast.NodeTransformer):
    def __init__(self, m):
        self.m = m

    def visit_Name(self, n):
        if n.id in self.m and isinstance(n.ctx, ast.Load):
            return ast.copy_location(ast.Name(id=self.m[n.id], ctx=ast.Load()), n)
        return n


_IDX = []


def index():
    if not _IDX:
        p = os.environ.get("PLC_CONALA_INDEX", "")
        _IDX.append(pickle.load(open(p, "rb")) if p and os.path.exists(p) else None)
    return _IDX[0]


def candidates(task, k=40, max_check=200):
    idx = index()
    if idx is None or not task.examples:
        return []
    import prior
    import mined_retrieve
    ws = prior.words(task.description, task.name)
    cands = []
    for i, s in idx.top(ws, len(task.params), k):
        r = idx.rows[i]
        e = ast.parse(r["snippet"], mode="eval").body
        for perm in itertools.permutations(task.params):
            body = ast.unparse(_Rename(dict(zip(r["free"], perm))).visit(ast.parse(r["snippet"], mode="eval")).body)
            imp = "".join(f"    import {m}\n" for m in r["mods"])
            head = task.prompt.rstrip() + "\n" if task.bench == "humaneval" else \
                f"def {task.name}({', '.join(task.params)}):\n"
            cands.append({"source": "conala", "ref": r["intent"][:80], "sim": round(s, 3),
                          "code": head + imp + f"    return {body}\n", "expr": "conala:" + body[:100]})
    cands = cands[:max_check]
    ok = mined_retrieve.check(task, [c["code"] for c in cands])
    return [c for c, g in zip(cands, ok) if g]


if __name__ == "__main__":
    if sys.argv[1] == "build":
        import conala_retrieve
        conala_retrieve.build(sys.argv[2])
