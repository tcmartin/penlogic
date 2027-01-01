"""Round 6 corpora: downloaded description->code data, deduplicated against MBPP, HumanEval and
both blind sets (blocklist6.py hashes only).

Sources (each in its own folder under /media/trevor/New Volume/datasets-nonneural/, treated as
untrusted data: only parsed, never imported or executed here):
  conala          CoNaLa mined intent -> snippet pairs (one-line snippets)
  codesearchnet   CodeSearchNet Python docstring -> function pairs (train split)
  apps            APPS train problems -> first solution (stdin/stdout programs)
  codecontests    CodeContests train problems -> first Python 3 solution (8 of 39 shards)
  pydocs          Python 3.12 library reference: signature line -> first sentence of its text

Outputs:
  data/corpus6/funcs.jsonl   functions in mine.py's pair format (retrieval + prior): CodeSearchNet
  data/corpus6/docs.jsonl    description/code documents for the word->operation prior (all sources)
  data/corpus6/stats.json    kept / dropped counts per source and reason

usage: .venv/bin/python -I corpus6.py
"""
import ast
import glob
import hashlib
import io
import json
import os
import re
import sys
import textwrap
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mine  # noqa: E402

SRC = "/media/trevor/New Volume/datasets-nonneural"
OUT = os.path.join(HERE, "data", "corpus6")
BL = json.load(open(os.path.join(HERE, "data", "blocklist6.json")))
BL = {k: set(v) for k, v in BL.items()}
STDLIB = set(sys.stdlib_module_names)


def h(s):
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def norm_text(t):
    return " ".join(re.findall(r"[a-z0-9]+", t.lower()))


def shingles(t, n=8):
    w = norm_text(t).split()
    return {h(" ".join(w[i:i + n])) for i in range(len(w) - n + 1)}


class Stats:
    def __init__(self):
        self.d = {}

    def add(self, src, key):
        s = self.d.setdefault(src, {})
        s[key] = s.get(key, 0) + 1


ST = Stats()


def text_blocked(src, text):
    if h(norm_text(text)) in BL["text"]:
        ST.add(src, "dropped_text")
        return True
    if shingles(text) & BL["shingle"]:
        ST.add(src, "dropped_shingle")
        return True
    return False


def first_para(t, limit=400):
    t = t.strip().split("\n\n")[0]
    return " ".join(t.split())[:limit]


def func_from_source(code):
    try:
        tree = ast.parse(textwrap.dedent(code))
    except (SyntaxError, ValueError):
        return None, None
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    return (fns[0], tree) if fns else (None, None)


def conala(docs, seen):
    p = os.path.join(SRC, "conala", "conala-mined.json")
    for line in open(p):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        ST.add("conala", "read")
        intent, snip = r.get("intent") or "", r.get("snippet") or ""
        if not intent or not snip or r.get("prob", 0) < 0.3:
            ST.add("conala", "low_prob")
            continue
        k = h(snip)
        if k in seen:
            ST.add("conala", "dup")
            continue
        seen.add(k)
        if text_blocked("conala", intent):
            continue
        docs.write(json.dumps({"key": "conala/" + str(r.get("id")), "text": intent, "name": "",
                               "code": snip, "source": "conala"}) + "\n")
        ST.add("conala", "kept")


def codesearchnet(funcs, docs, seen):
    import pyarrow.parquet as pq
    f = pq.ParquetFile(os.path.join(SRC, "codesearchnet-python", "train.parquet"))
    for batch in f.iter_batches(batch_size=5000, columns=["func_name", "whole_func_string",
                                                           "func_documentation_string", "repository_name"]):
        for r in batch.to_pylist():
            ST.add("codesearchnet", "read")
            doc = first_para(r["func_documentation_string"] or "")
            if len(doc) < 12:
                ST.add("codesearchnet", "no_doc")
                continue
            fn, tree = func_from_source(r["whole_func_string"] or "")
            if fn is None:
                ST.add("codesearchnet", "unparsable")
                continue
            if fn.args.args and fn.args.args[0].arg in ("self", "cls"):
                ST.add("codesearchnet", "method")
                continue
            nlines = (fn.end_lineno or fn.lineno) - fn.lineno + 1
            if nlines > 40:
                ST.add("codesearchnet", "too_long")
                continue
            try:
                nb = mine.norm_body(fn)
            except Exception:
                continue
            if nb in seen:
                ST.add("codesearchnet", "dup")
                continue
            seen.add(nb)
            if nb in BL["body"]:
                ST.add("codesearchnet", "dropped_body")
                continue
            if h(fn.name) in BL["name"]:
                ST.add("codesearchnet", "dropped_name")
                continue
            if text_blocked("codesearchnet", doc):
                continue
            code = mine.strip_doc(ast.unparse(fn))
            if not code:
                continue
            fr = mine.free_names(fn)
            mods = sorted(n for n in fr if n in STDLIB)
            sc = not (fr - set(mods))
            args = fn.args
            funcs.write(json.dumps({
                "name": fn.name, "desc": doc, "kind": "doc", "code": code, "arity": len(args.args),
                "nreq": len(args.args) - len(args.defaults), "vararg": bool(args.vararg or args.kwarg),
                "self_contained": sc, "imports": [f"import {m}" for m in mods],
                "path": "codesearchnet:" + (r.get("repository_name") or ""), "body_hash": nb}) + "\n")
            docs.write(json.dumps({"key": "csn/" + nb, "text": doc, "name": fn.name, "code": code,
                                   "source": "codesearchnet"}) + "\n")
            ST.add("codesearchnet", "kept")


def apps(docs, seen):
    for line in open(os.path.join(SRC, "apps", "train.jsonl")):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        ST.add("apps", "read")
        try:
            sols = json.loads(r.get("solutions") or "[]")
        except ValueError:
            sols = []
        if not sols:
            ST.add("apps", "no_solution")
            continue
        desc = first_para(r.get("question") or "")
        code = sols[0]
        k = h(code)
        if k in seen:
            ST.add("apps", "dup")
            continue
        seen.add(k)
        if text_blocked("apps", desc):
            continue
        docs.write(json.dumps({"key": f"apps/{r.get('problem_id')}", "text": desc, "name": "", "code": code,
                               "source": "apps", "difficulty": r.get("difficulty")}) + "\n")
        ST.add("apps", "kept")


def codecontests(docs, seen):
    import pyarrow.parquet as pq
    for p in sorted(glob.glob(os.path.join(SRC, "codecontests", "*.parquet"))):
        f = pq.ParquetFile(p)
        for batch in f.iter_batches(batch_size=200, columns=["name", "description", "solutions"]):
            for r in batch.to_pylist():
                ST.add("codecontests", "read")
                sol = r.get("solutions") or {}
                langs, codes = sol.get("language") or [], sol.get("solution") or []
                py = [c for l, c in zip(langs, codes) if l == 3]
                if not py:
                    ST.add("codecontests", "no_python3")
                    continue
                desc = first_para(r.get("description") or "")
                k = h(py[0])
                if k in seen:
                    ST.add("codecontests", "dup")
                    continue
                seen.add(k)
                if text_blocked("codecontests", desc):
                    continue
                docs.write(json.dumps({"key": "cc/" + (r.get("name") or k), "text": desc, "name": "",
                                       "code": py[0], "source": "codecontests"}) + "\n")
                ST.add("codecontests", "kept")


SIG = re.compile(r"^([a-z_][\w.]*)\(([^)]*)\)\s*$")


def pydocs(docs, seen):
    z = zipfile.ZipFile(os.path.join(SRC, "python-docs", "python-3.12-docs-text.zip"))
    for name in z.namelist():
        if "/library/" not in name or not name.endswith(".txt"):
            continue
        lines = z.read(name).decode("utf-8", "replace").split("\n")
        for i, ln in enumerate(lines):
            m = SIG.match(ln.strip())
            if not m or ln.startswith(" ") and not ln.startswith("   ") and False:
                continue
            body = []
            for l2 in lines[i + 1:i + 12]:
                if not l2.strip():
                    if body:
                        break
                    continue
                if not l2.startswith(" "):
                    break
                body.append(l2.strip())
            text = " ".join(body)
            sent = re.split(r"(?<=[.!?])\s", text)[0][:300]
            if len(sent) < 12:
                continue
            ST.add("pydocs", "read")
            func = m.group(1)
            k = h(func + sent)
            if k in seen:
                ST.add("pydocs", "dup")
                continue
            seen.add(k)
            if text_blocked("pydocs", sent):
                continue
            last = func.split(".")[-1]
            code = f"_ = x.{last}()" if "." in func and func.split(".")[0] in ("str", "list", "dict", "set",
                                                                              "bytes", "int", "float") \
                else f"_ = {func}(x)"
            docs.write(json.dumps({"key": "pydocs/" + func, "text": sent, "name": last, "code": code,
                                   "source": "pydocs"}) + "\n")
            ST.add("pydocs", "kept")


def main():
    os.makedirs(OUT, exist_ok=True)
    seen = set()
    with open(os.path.join(OUT, "funcs.jsonl"), "w") as funcs, open(os.path.join(OUT, "docs.jsonl"), "w") as docs:
        for name, fn in (("pydocs", lambda: pydocs(docs, seen)), ("conala", lambda: conala(docs, seen)),
                         ("apps", lambda: apps(docs, seen)), ("codecontests", lambda: codecontests(docs, seen)),
                         ("codesearchnet", lambda: codesearchnet(funcs, docs, seen))):
            try:
                fn()
            except FileNotFoundError as e:
                ST.add(name, "missing")
                print(name, "missing", e, flush=True)
            print(name, ST.d.get(name), flush=True)
            json.dump(ST.d, open(os.path.join(OUT, "stats.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
