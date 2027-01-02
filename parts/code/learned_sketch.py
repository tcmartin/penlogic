"""A sketch library that grows from verified programs (self-training).

Every program the system verified (learn.py harvest: hidden checks passed, and for
MBPP programs agreement with the reference) becomes a learned sketch: its code with
two kinds of holes,
  predicate holes  the test of an `if`, `while`, conditional expression or
                   comprehension filter that mentions a loop variable;
  constant holes   integer literals.
At answer time the learned sketches whose descriptions are closest to the task
(BM25) and whose arity fits are re-instantiated: as found, with one predicate
hole refilled from a bank of predicates over that variable, or with one constant
changed to a number the task mentions. The variants are checked on the examples
in the sandbox like every other candidate (source "learned").

usage: python3.12 learned_sketch.py build DOCS.jsonl[,..] OUT.jsonl
"""
import ast
import json
import math
import os
import re

import prior

PRED_BANK = ["{v} % 2 == 0", "{v} % 2 == 1", "{v} > 0", "{v} < 0", "{v} % {k} == 0", "{v} % {k} != 0",
             "{v} > {k}", "{v} < {k}", "{v} >= {k}", "{v} == {k}", "str({v}) == str({v})[::-1]",
             "{v} > 1 and all({v} % d for d in range(2, int({v} ** 0.5) + 1))",
             "{v} >= 0 and int({v} ** 0.5) ** 2 == {v}", "{v} > 0 and {v} & ({v} - 1) == 0",
             "abs({v}) % 10 == {k}"]
STR_BANK = ["{v}.isupper()", "{v}.islower()", "{v}.isdigit()", "{v}.isalpha()", "{v} == {v}[::-1]",
            "len({v}) > {k}", "len({v}) < {k}", "len({v}) % 2 == 0", "{v}[:1].isupper()",
            "{v}[:1].lower() in 'aeiou'", "{v} in 'aeiouAEIOU'", "{v} not in 'aeiouAEIOU'", "{v}.isspace()"]

_LIB = []


def _names_in(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def loop_vars(tree):
    vs = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.For, ast.comprehension)):
            vs |= {t.id for t in ast.walk(n.target) if isinstance(t, ast.Name)}
        elif isinstance(n, ast.Lambda):
            vs |= {a.arg for a in n.args.args}
    return vs


def pred_holes(tree):
    """(node, variable) for tests that mention a loop variable."""
    lv = loop_vars(tree)
    out = []
    for n in ast.walk(tree):
        tests = []
        if isinstance(n, (ast.If, ast.While, ast.IfExp)):
            tests.append((n, "test"))
        elif isinstance(n, ast.comprehension):
            tests += [(n, ("ifs", i)) for i in range(len(n.ifs))]
        for holder, field in tests:
            node = getattr(holder, field) if isinstance(field, str) else holder.ifs[field[1]]
            vs = _names_in(node) & lv
            if len(vs) == 1:
                out.append((holder, field, vs.pop()))
    return out


def build(docs_paths, out):
    seen = set()
    n = 0
    with open(out, "w") as fh:
        for p in docs_paths.split(","):
            if not p or not os.path.exists(p):
                continue
            for line in open(p):
                d = json.loads(line)
                code = d["code"]
                try:
                    tree = ast.parse(code)
                except SyntaxError:
                    continue
                fns = [x for x in tree.body if isinstance(x, ast.FunctionDef)]
                if not fns:
                    continue
                main = fns[-1]
                key = re.sub(r"\s+", " ", ast.unparse(main.body if len(main.body) > 1 else main.body[0]))
                if key in seen:
                    continue
                seen.add(key)
                holes = len(pred_holes(tree)) + sum(isinstance(x, ast.Constant) and type(x.value) is int
                                                    for x in ast.walk(main))
                fh.write(json.dumps({"text": d["text"], "name": main.name, "arity": len(main.args.args),
                                     "code": code, "holes": holes, "source": d.get("source"),
                                     "key": d.get("key")}) + "\n")
                n += 1
    print("learned sketches", n)


class Library:
    def __init__(self, rows):
        self.rows = rows
        self.post = {}
        self.dl = []
        for i, r in enumerate(rows):
            ws = list(prior.words(r["text"], ""))
            self.dl.append(len(ws))
            for w in set(ws):
                self.post.setdefault(w, []).append(i)
        self.avg = sum(self.dl) / max(1, len(rows))

    def top(self, ws, arity, k=10, exclude_key=None):
        sc = {}
        N = len(self.rows)
        for w in set(ws):
            p = self.post.get(w, [])
            idf = math.log(1 + (N - len(p) + 0.5) / (len(p) + 0.5))
            for i in p:
                r = self.rows[i]
                if r["arity"] != arity or (exclude_key and r.get("key") == exclude_key):
                    continue
                sc[i] = sc.get(i, 0.0) + idf / (1 + 0.5 * self.dl[i] / self.avg)
        return sorted(sc.items(), key=lambda kv: -kv[1])[:k]


def library():
    if not _LIB:
        p = os.environ.get("PLC_SKETCH_LIB", "")
        _LIB.append(Library([json.loads(l) for l in open(p)]) if p and os.path.exists(p) else None)
    return _LIB[0]


def variants(code, consts, limit=40):
    """The sketch itself, then single predicate-hole and constant-hole refills."""
    out = [code]
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return out
    ks = [c for c in consts if type(c) is int and 0 <= c <= 1000][:4] or [2, 3]
    for holder, field, v in pred_holes(tree):
        old = getattr(holder, field) if isinstance(field, str) else holder.ifs[field[1]]
        bank = PRED_BANK + STR_BANK
        for pat in bank:
            for k in (ks if "{k}" in pat else [None]):
                src = pat.format(v=v, k=k)
                try:
                    new = ast.parse(src, mode="eval").body
                except SyntaxError:
                    continue
                if isinstance(field, str):
                    setattr(holder, field, new)
                else:
                    holder.ifs[field[1]] = new
                out.append(ast.unparse(tree))
                if isinstance(field, str):
                    setattr(holder, field, old)
                else:
                    holder.ifs[field[1]] = old
                if len(out) >= limit:
                    return out
    for node in [x for x in ast.walk(tree) if isinstance(x, ast.Constant) and type(x.value) is int][:3]:
        o = node.value
        for k in ks:
            if k != o:
                node.value = k
                out.append(ast.unparse(tree))
                node.value = o
    return out[:limit]


def candidates(task, k=8, exclude_key=None):
    lib = library()
    if lib is None or not task.examples:
        return []
    import solve
    import mined_retrieve
    ws = prior.words(task.description, task.name)
    consts = [c for c, _ in solve.constants_for(task)]
    cands = []
    for i, s in lib.top(ws, len(task.params), k, exclude_key):
        r = lib.rows[i]
        for v in variants(r["code"], consts):
            try:
                main = [x for x in ast.parse(v).body if isinstance(x, ast.FunctionDef)][-1].name
            except Exception:
                continue
            c = v + (f"\n\n{task.name} = {main}\n" if main != task.name else "\n")
            if task.bench == "humaneval":
                c = task.prompt.rstrip() + "\n    pass\n\n" + c
            cands.append({"source": "learned", "ref": r.get("key"), "sim": round(s, 3), "code": c,
                          "expr": "learned:" + str(r.get("key"))})
    cands = cands[:240]
    ok = mined_retrieve.check(task, [c["code"] for c in cands])
    return [c for c, g in zip(cands, ok) if g]


if __name__ == "__main__":
    import sys
    if sys.argv[1] == "build":
        build(sys.argv[2], sys.argv[3])
