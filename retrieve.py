"""Retrieval + adaptation.

Three indexes, all searched with BM25 over description/docstring words:
  corpus  : MBPP train/validation/prompt solutions + dev-split references
            (a dev task never retrieves its own reference)
  library : self-contained functions mined from stdlib and site-packages
            (build_index.py)
  stdlib  : callables in pure stdlib modules, used as `module.f(args)`
Candidates are renamed to the target function (an alias line) and kept only
if they pass every example in the prompt, run in the sandbox.
"""
import ast
import inspect
import itertools
import json
import math
import os
import re
import subprocess
import tempfile
import collections
import warnings

import prior
import sandbox
import tasks

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))


class BM25:
    def __init__(self, docs, k1=1.2, b=0.75):
        self.docs = docs  # list of word lists
        self.N = len(docs)
        self.avg = sum(len(d) for d in docs) / max(1, self.N)
        self.df = collections.Counter()
        for d in docs:
            self.df.update(set(d))
        self.tf = [collections.Counter(d) for d in docs]
        self.k1, self.b = k1, b
        self.inv = collections.defaultdict(list)
        for i, d in enumerate(docs):
            for w in set(d):
                self.inv[w].append(i)

    def idf(self, w):
        n = self.df.get(w, 0)
        return math.log(1 + (self.N - n + 0.5) / (n + 0.5))

    def top(self, q, k=20, exclude=()):
        sc = collections.defaultdict(float)
        for w in set(q):
            if w not in self.inv:
                continue
            idf = self.idf(w)
            for i in self.inv[w]:
                tf = self.tf[i][w]
                dl = len(self.docs[i])
                sc[i] += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * dl / self.avg))
        best = sorted(sc.items(), key=lambda x: -x[1])
        return [(i, s) for i, s in best if i not in exclude][:k]

    def self_score(self, q):
        return sum(self.idf(w) for w in set(q))


def toks(text, name=""):
    return sorted(prior.words(text, name))


def main_function(code, prefer=None):
    try:
        tree = ast.parse(code)
    except Exception:
        return None
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not fns:
        return None
    if prefer:
        for f in fns:
            if f.name == prefer:
                return f
    return fns[-1]


STDLIB_MODULES = ["math", "statistics", "string", "itertools", "collections", "operator", "functools",
                  "heapq", "bisect", "textwrap", "fractions", "cmath", "calendar", "re", "unicodedata"]
BUILTIN_SAFE = ["abs", "all", "any", "bin", "bool", "chr", "divmod", "float", "hex", "int", "len", "list",
                "max", "min", "oct", "ord", "pow", "reversed", "round", "set", "sorted", "str", "sum",
                "tuple", "zip", "enumerate", "dict"]


def stdlib_entries():
    import importlib
    out = []
    for m in STDLIB_MODULES:
        mod = importlib.import_module(m)
        for n in dir(mod):
            if n.startswith("_"):
                continue
            f = getattr(mod, n)
            if not callable(f) or inspect.isclass(f) and m not in ("collections", "fractions"):
                continue
            doc = (inspect.getdoc(f) or "")[:400]
            if not doc:
                continue
            out.append({"call": f"{m}.{n}", "doc": doc, "name": n})
    import builtins
    for n in BUILTIN_SAFE:
        out.append({"call": n, "doc": (inspect.getdoc(getattr(builtins, n)) or "")[:400], "name": n})
    for typ, tn in ((str, "str"), (list, "list"), (dict, "dict"), (tuple, "tuple")):
        for n in dir(typ):
            if n.startswith("_"):
                continue
            out.append({"call": f"{tn}.{n}", "doc": (inspect.getdoc(getattr(typ, n)) or "")[:400],
                        "name": n})
    return out


class Retriever:
    def __init__(self, corpus_docs, lib_docs, std_docs):
        self.corpus = corpus_docs
        self.lib = lib_docs
        self.std = std_docs
        self.bm_corpus = BM25([d["toks"] for d in corpus_docs])
        self.bm_lib = BM25([d["toks"] for d in lib_docs])
        self.bm_std = BM25([d["toks"] for d in std_docs])

    @classmethod
    def load(cls, include_dev=True, use_corpus=True, use_lib=True, use_std=True):
        corpus = []
        if use_corpus:
            for key, text, name, code in prior.corpus(include_dev):
                corpus.append({"key": key, "text": text, "name": name, "code": code,
                               "toks": toks(text, name)})
        lib = []
        if use_lib:
            for line in open(os.path.join(HERE, "data", "code_index.jsonl")):
                r = json.loads(line)
                lib.append(dict(r, toks=toks(r["doc"].split("\n\n")[0], r["name"])))
        std = []
        if use_std:
            for r in stdlib_entries():
                std.append(dict(r, toks=toks(r["doc"].split("\n\n")[0], r["name"])))
        return cls(corpus, lib, std)

    # ------------------------------------------------------------------
    def _adapt(self, code, main, task):
        """Rename/wrap so `task.name` with task.params calls `main`."""
        nargs = len(main.args.args)
        nreq = nargs - len(main.args.defaults)
        k = len(task.params)
        if not (nreq <= k <= nargs):
            return []
        outs = []
        alias = f"\n\n{task.name} = {main.name}\n" if main.name != task.name else "\n"
        outs.append(code + alias)
        if k == 2:
            ps = ", ".join(task.params)
            outs.append(code + f"\n\ndef {task.name}({ps}):\n    return {main.name}({task.params[1]}, {task.params[0]})\n")
        return outs

    def _std_cands(self, task, hits):
        outs = []
        k = len(task.params)
        for i, s in hits:
            d = self.std[i]
            call = d["call"]
            imp = ""
            if "." in call and call.split(".")[0] in STDLIB_MODULES:
                imp = f"    import {call.split('.')[0]}\n"
            for perm in itertools.permutations(task.params):
                for wrap in ("{}", "list({})", "len({})", "sorted({})", "tuple({})", "int({})", "str({})"):
                    if call.startswith(("str.", "list.", "dict.", "tuple.")):
                        meth = call.split(".", 1)[1]
                        if k == 0:
                            continue
                        inner = f"{perm[0]}.{meth}({', '.join(perm[1:])})"
                    else:
                        inner = f"{call}({', '.join(perm)})"
                    body = imp + "    return " + wrap.format(inner)
                    outs.append((f"def {task.name}({', '.join(task.params)}):\n{body}\n", s, call))
        return outs

    def check(self, task, codes):
        if not codes:
            return []
        tests = tasks.example_program(task, "")
        job = json.dumps({"cands": codes, "tests": tests, "secs": 0.5, "total": 5})
        with tempfile.TemporaryDirectory(prefix="plr-") as d:
            cmd = ["unshare", "-rn", sandbox.PY, "-I", os.path.join(HERE, "check_many.py")]
            try:
                p = subprocess.run(cmd, input=job, capture_output=True, text=True, cwd=d,
                                   timeout=90, preexec_fn=sandbox._limits(20),
                                   env={"PATH": "/usr/bin:/bin", "HOME": d})
                stdout = p.stdout
            except subprocess.TimeoutExpired as e:
                stdout = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
            prog = stdout.split("@@START@@", 1)[-1].split("\n", 1)[0]
            res = [c == "1" for c in prog]
            return res + [False] * (len(codes) - len(res))

    def _const_variants(self, code, limit=150):
        """Versions of `code` with one or two numeric constants changed."""
        try:
            tree = ast.parse(code)
        except Exception:
            return []
        nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Constant)
                 and type(n.value) in (int, float) and not isinstance(n.value, bool)]
        if not nodes or len(nodes) > 6:
            return []
        grid = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0.5]
        out = []
        idx = list(range(len(nodes)))

        def emit(assign):
            olds = [nodes[i].value for i in assign]
            for i, v in assign.items():
                nodes[i].value = v
            try:
                out.append((ast.unparse(tree), len(assign)))
            finally:
                for (i, _), o in zip(assign.items(), olds):
                    nodes[i].value = o
        for i in idx:
            o = nodes[i].value
            for v in grid + [o + 1, o - 1, o * 2]:
                if v != o:
                    emit({i: v})
        if len(nodes) <= 3:
            for i, j in itertools.combinations(idx, 2):
                for v in grid[:9]:
                    for w in grid[:9]:
                        if v != nodes[i].value and w != nodes[j].value:
                            emit({i: v, j: w})
                            if len(out) >= limit:
                                return out
        return out[:limit]

    def candidates(self, task, deadline=None, k_corpus=25, k_lib=15, k_std=12, k_var=12):
        if not task.examples:
            return self.unchecked(task)
        q = toks(task.description, task.name)
        qn = max(1e-9, self.bm_corpus.self_score(q))
        out = []
        own = f"{task.bench}/{task.task_id}"
        exclude = {i for i, d in enumerate(self.corpus) if d["key"] == own}
        codes, meta = [], []
        for i, s in self.bm_corpus.top(q, k_corpus, exclude):
            d = self.corpus[i]
            m = main_function(d["code"], prefer=d["name"] or None)
            if m is None:
                continue
            for c in self._adapt(d["code"], m, task):
                codes.append(c)
                meta.append(("corpus", d["key"], s / qn))
        for i, s in self.bm_lib.top(q, k_lib):
            d = self.lib[i]
            m = main_function(d["code"])
            if m is None:
                continue
            for c in self._adapt(d["code"], m, task):
                codes.append(c)
                meta.append(("library", d["path"] + ":" + d["name"], s / max(1e-9, self.bm_lib.self_score(q))))
        for c, s, call in self._std_cands(task, self.bm_std.top(q, k_std)):
            codes.append(c)
            meta.append(("stdlib", call, s / max(1e-9, self.bm_std.self_score(q))))
        # constant variants of the closest corpus functions ("templates")
        for i, s in self.bm_corpus.top(q, k_var, exclude):
            d = self.corpus[i]
            for vcode, nchg in self._const_variants(d["code"]):
                m = main_function(vcode, prefer=d["name"] or None)
                if m is None:
                    continue
                for c in self._adapt(vcode, m, task)[:1]:
                    codes.append(c)
                    meta.append(("template%d" % nchg, d["key"], s / qn))
        if task.bench == "humaneval":
            codes = [task.prompt.rstrip() + "\n    pass\n\n" + c for c in codes]
        ok = self.check(task, codes)
        seen = set()
        for c, (src, key, sim), good in zip(codes, meta, ok):
            if src.startswith("template") and (("corpus", key) in seen):
                continue  # the unmodified function already passes
            if good and (src, key) not in seen:
                seen.add((src, key))
                out.append({"source": "retrieval-" + src, "ref": key, "sim": round(sim, 3), "code": c,
                            "expr": key})
        return out

    def unchecked(self, task):
        """No examples: return the top corpus hit if it is very similar (unverified)."""
        q = toks(task.description, task.name)
        qn = max(1e-9, self.bm_corpus.self_score(q))
        own = f"{task.bench}/{task.task_id}"
        exclude = {i for i, d in enumerate(self.corpus) if d["key"] == own}
        out = []
        for i, s in self.bm_corpus.top(q, 3, exclude):
            d = self.corpus[i]
            m = main_function(d["code"], prefer=d["name"] or None)
            if m is None:
                continue
            for c in self._adapt(d["code"], m, task)[:1]:
                if task.bench == "humaneval":
                    c = task.prompt.rstrip() + "\n    pass\n\n" + c
                out.append({"source": "retrieval-unchecked", "ref": d["key"], "sim": round(s / qn, 3),
                            "code": c, "expr": d["key"], "unchecked": True})
        return out
