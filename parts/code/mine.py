"""Mine description -> code pairs from local Python.

Walks the stdlib, site-packages of every local environment, venvs and the repos
under ~/Projects. Every top-level function (and @staticmethod) with a docstring,
or with a comment line right above its `def`, becomes a pair:
  description  first paragraph of the docstring (or the comment)
  code         the function's source, docstring removed
with its name, arity, whether it only uses builtins and stdlib modules
("self_contained"), and the stdlib imports it needs.

Deduplication: identical files are read once (content hash); identical functions
once (hash of the body with local names normalised).

Contamination: a function is dropped if its name equals a HumanEval or MBPP
test-split function name, if its normalised body equals a reference solution's,
or if its description shares an 8-word phrase with a benchmark description.
MBPP's train/validation/prompt splits are training data and are not excluded.
Paths under /srv/ai/sealed and this project are never read.

usage: python3.12 mine.py OUT.jsonl [--max-files N]
"""
import ast
import builtins
import hashlib
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOTS = ["/usr/lib/python3.12", "/usr/lib/python3/dist-packages", "/usr/local/lib/python3.12/dist-packages",
         "/home/trevor/anaconda3/envs", "/home/trevor/anaconda3/lib", "/srv/ai/venvs",
         "/home/trevor/.local/lib", "/home/trevor/Projects", "/srv/ai/projects"]
SKIP_DIRS = ("/srv/ai/sealed", HERE, "/.git", "/node_modules", "/__pycache__", "/test/", "/tests/")
BUILTINS = set(dir(builtins))
STDLIB = set(getattr(sys, "stdlib_module_names", ()))


def norm_body(fn):
    """Body with docstring removed and local names renamed in order of appearance."""
    body = fn.body
    if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
            and isinstance(body[0].value.value, str):
        body = body[1:]
    names = {}
    for a in fn.args.args + fn.args.kwonlyargs:
        names.setdefault(a.arg, f"v{len(names)}")
    out = []
    for st in body:
        for n in ast.walk(st):
            if isinstance(n, ast.Name) and n.id not in BUILTINS:
                names.setdefault(n.id, f"v{len(names)}")
    for st in body:
        s = ast.dump(st, annotate_fields=False)
        out.append(s)
    text = "\n".join(out)
    text = _QNAME.sub(lambda m: "'" + names.get(m.group(1), m.group(1)) + "'", text)
    return hashlib.sha1(text.encode()).hexdigest()


_QNAME = re.compile(r"'([A-Za-z_]\w*)'")


def phrases(text, n=8):
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def benchmark_blocklist():
    sys.path.insert(0, HERE)
    import tasks
    names, bodies, phr = set(), set(), set()
    for b in ("humaneval", "mbpp"):
        for t in tasks.load(b):
            names.add(t.name)
            phr |= phrases(t.description)
            code = t.prompt + t._reference if b == "humaneval" else t._reference
            try:
                for n in ast.walk(ast.parse(code)):
                    if isinstance(n, ast.FunctionDef):
                        bodies.add(norm_body(n))
                        names.add(n.name)
            except SyntaxError:
                pass
    return names, bodies, phr


def describe(fn, lines):
    doc = ast.get_docstring(fn)
    if doc:
        para = doc.strip().split("\n\n")[0]
        return " ".join(para.split())[:400], "doc"
    # a comment line right above the def (decorators skipped)
    i = fn.lineno - 2 - len(fn.decorator_list)
    com = []
    while i >= 0 and lines[i].strip().startswith("#"):
        com.insert(0, lines[i].strip().lstrip("#").strip())
        i -= 1
    if com:
        return " ".join(com)[:400], "comment"
    return None, None


def free_names(fn):
    bound = {a.arg for a in fn.args.args + fn.args.kwonlyargs}
    if fn.args.vararg:
        bound.add(fn.args.vararg.arg)
    if fn.args.kwarg:
        bound.add(fn.args.kwarg.arg)
    used = set()
    for n in ast.walk(fn):
        if isinstance(n, ast.Name):
            if isinstance(n.ctx, ast.Store):
                bound.add(n.id)
            else:
                used.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.Lambda)) and n is not fn:
            if isinstance(n, ast.FunctionDef):
                bound.add(n.name)
            for a in n.args.args:
                bound.add(a.arg)
        elif isinstance(n, ast.arg):
            bound.add(n.arg)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                bound.add((a.asname or a.name).split(".")[0])
        elif isinstance(n, ast.ExceptHandler) and n.name:
            bound.add(n.name)
    return used - bound - BUILTINS - {fn.name}


def file_imports(tree):
    """name -> import line, for stdlib modules imported at module level."""
    out = {}
    for n in tree.body:
        if isinstance(n, ast.Import):
            for a in n.names:
                top = a.name.split(".")[0]
                if top in STDLIB:
                    out[(a.asname or a.name).split(".")[0]] = f"import {a.name}" + (f" as {a.asname}" if a.asname else "")
        elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0 and n.module.split(".")[0] in STDLIB:
            for a in n.names:
                if a.name != "*":
                    out[a.asname or a.name] = f"from {n.module} import {a.name}" + (f" as {a.asname}" if a.asname else "")
    return out


def strip_doc(src):
    try:
        t = ast.parse(src)
        fn = t.body[0]
        if fn.body and isinstance(fn.body[0], ast.Expr) and isinstance(getattr(fn.body[0], "value", None), ast.Constant) \
                and isinstance(fn.body[0].value.value, str):
            fn.body = fn.body[1:] or [ast.Pass()]
        fn.decorator_list = []
        return ast.unparse(fn)
    except Exception:
        return None


def iter_files(max_files, roots=None):
    n = 0
    for root in roots or ROOTS:
        for d, dirs, files in os.walk(root, followlinks=False):
            if any(s in d + "/" for s in SKIP_DIRS):
                dirs[:] = []
                continue
            for f in files:
                if f.endswith(".py"):
                    p = os.path.join(d, f)
                    try:
                        if os.path.getsize(p) > 300_000:
                            continue
                    except OSError:
                        continue
                    yield p
                    n += 1
                    if max_files and n >= max_files:
                        return


def main():
    out = sys.argv[1]
    max_files = int(sys.argv[sys.argv.index("--max-files") + 1]) if "--max-files" in sys.argv else 0
    bl_names, bl_bodies, bl_phr = benchmark_blocklist()
    seen_files, seen_bodies = set(), set()
    skip_paths = set()
    if "--resume-from" in sys.argv:
        # continue an earlier mining run: skip files it already mined, keep its deduplication
        for pp in sys.argv[sys.argv.index("--resume-from") + 1].split(","):
            for line in open(pp):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                skip_paths.add(r["path"])
                seen_bodies.add(r["body_hash"])
    stats = dict(files=0, unique_files=0, funcs=0, kept=0, dup=0, contam_name=0, contam_body=0, contam_text=0)
    t0 = time.time()
    with open(out, "w") as fh:
        roots = sys.argv[sys.argv.index("--roots") + 1].split(",") if "--roots" in sys.argv else None
        for p in iter_files(max_files, roots):
            stats["files"] += 1
            if p in skip_paths:
                continue
            try:
                data = open(p, "rb").read()
            except OSError:
                continue
            h = hashlib.sha1(data).hexdigest()
            if h in seen_files:
                continue
            seen_files.add(h)
            stats["unique_files"] += 1
            try:
                src = data.decode("utf-8")
                tree = ast.parse(src)
            except Exception:
                continue
            lines = src.split("\n")
            imps = None
            for node in tree.body + [m for c in tree.body if isinstance(c, ast.ClassDef) for m in c.body
                                     if isinstance(m, ast.FunctionDef) and any(
                        getattr(d, "id", None) == "staticmethod" for d in m.decorator_list)]:
                if not isinstance(node, ast.FunctionDef) or node.name.startswith("__"):
                    continue
                nlines = (node.end_lineno or node.lineno) - node.lineno + 1
                if nlines > 40 or nlines < 2:
                    continue
                desc, kind = describe(node, lines)
                if not desc or len(desc) < 12:
                    continue
                stats["funcs"] += 1
                try:
                    nb = norm_body(node)
                except Exception:
                    continue
                if nb in seen_bodies:
                    stats["dup"] += 1
                    continue
                seen_bodies.add(nb)
                if node.name in bl_names:
                    stats["contam_name"] += 1
                    continue
                if nb in bl_bodies:
                    stats["contam_body"] += 1
                    continue
                if phrases(desc) & bl_phr:
                    stats["contam_text"] += 1
                    continue
                seg = ast.get_source_segment(src, node)
                if not seg:
                    continue
                code = strip_doc(seg)
                if not code:
                    continue
                fr = free_names(node)
                if imps is None:
                    imps = file_imports(tree)
                need = sorted(fr & set(imps))
                sc = not (fr - set(imps))
                args = node.args
                fh.write(json.dumps({
                    "name": node.name, "desc": desc, "kind": kind, "code": code,
                    "arity": len(args.args), "nreq": len(args.args) - len(args.defaults),
                    "vararg": bool(args.vararg or args.kwarg), "self_contained": sc,
                    "imports": [imps[n] for n in need], "path": p, "body_hash": nb}) + "\n")
                stats["kept"] += 1
            if stats["unique_files"] % 2000 == 0:
                print(json.dumps(stats), round(time.time() - t0), flush=True)
    print("FINAL", json.dumps(stats), round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
