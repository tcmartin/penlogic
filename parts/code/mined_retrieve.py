"""Generation by retrieval plus editing, over the mined corpus (mine.py).

Index: BM25 over the descriptions (and split names) of self-contained mined
functions with 1-4 positional parameters. For a task:
  1. fetch the nearest functions whose arity fits the signature;
  2. adapt: rename to the task's function, try both argument orders for two
     parameters, add the stdlib imports the function needs;
  3. edit: change one or two numeric constants, or swap an operation for its
     counterpart when the description asks for it (max/min, </>, upper/lower,
     any/all, first/last, ascending/descending, even/odd, ...);
  4. rank edits with the code n-gram model (codelm.py) and keep the most natural;
  5. run everything on the prompt's examples in the sandbox; keep what passes.

usage: python3.12 mined_retrieve.py index PAIRS.jsonl OUT.pkl
"""
import ast
import json
import math
import os
import pickle
import re
import subprocess
import tempfile

import prior
import sandbox
import tasks

HERE = os.path.dirname(os.path.abspath(__file__))

SWAPS = [
    (r"\bmax\(", "min(", {"minimum", "smallest", "least", "lowest", "min", "shortest"}),
    (r"\bmin\(", "max(", {"maximum", "largest", "greatest", "highest", "max", "longest", "biggest"}),
    (r"\.upper\(\)", ".lower()", {"lower", "lowercase"}), (r"\.lower\(\)", ".upper()", {"upper", "uppercase"}),
    (r"\bany\(", "all(", {"all", "every"}), (r"\ball\(", "any(", {"any", "some"}),
    (r"reverse=True", "reverse=False", {"ascending", "increasing"}),
    (r"reverse=False", "reverse=True", {"descending", "decreasing", "reverse"}),
    (r"\[0\]", "[-1]", {"last", "end"}), (r"\[-1\]", "[0]", {"first", "start"}),
    (r"% 2 == 0", "% 2 == 1", {"odd"}), (r"% 2 == 1", "% 2 == 0", {"even"}), (r"% 2 != 0", "% 2 == 0", {"even"}),
    (r"(?<![<>=!])< ", "> ", {"greater", "larger", "more", "above", "longer", "bigger"}),
    (r"(?<![<>=!-])> ", "< ", {"less", "smaller", "fewer", "below", "shorter"}),
    (r"\.startswith\(", ".endswith(", {"end", "ends", "ending", "suffix"}),
    (r"\.endswith\(", ".startswith(", {"start", "starts", "starting", "prefix"}),
    (r"\bsum\(", "math.prod(", {"product", "multiply", "multiplication"}),
    (r"\.isupper\(\)", ".islower()", {"lower", "lowercase"}), (r"\.islower\(\)", ".isupper()", {"upper", "uppercase"}),
]


def toks(text, name=""):
    return list(prior.words(text, name))


class MinedIndex:
    def __init__(self, docs):
        self.docs = docs
        self.N = len(docs)
        self.post = {}
        self.dl = []
        for i, d in enumerate(docs):
            ws = toks(d["desc"], d["name"])
            self.dl.append(len(ws))
            for w in set(ws):
                self.post.setdefault(w, []).append((i, ws.count(w)))
        self.avg = sum(self.dl) / max(1, self.N)

    def top(self, q, k=40, arity=None, k1=1.2, b=0.75):
        sc = {}
        for w in set(q):
            p = self.post.get(w)
            if not p or len(p) > self.N * 0.2:
                continue
            idf = math.log(1 + (self.N - len(p) + 0.5) / (len(p) + 0.5))
            for i, tf in p:
                d = self.docs[i]
                if arity is not None and not (d["nreq"] <= arity <= d["arity"]):
                    continue
                sc[i] = sc.get(i, 0.0) + idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * self.dl[i] / self.avg))
        best = sorted(sc.items(), key=lambda kv: -kv[1])[:k]
        mx = max((s for _, s in best), default=1.0)
        return [(i, s / max(mx, 1e-9)) for i, s in best]


def build_index(pairs, out):
    docs = []
    for line in open(pairs):
        r = json.loads(line)
        if not r["self_contained"] or r["vararg"] or not (1 <= r["nreq"] <= 4) or r["arity"] > 5:
            continue
        if len(r["code"]) > 1500:
            continue
        docs.append({"name": r["name"], "desc": r["desc"], "code": r["code"], "imports": r["imports"],
                     "arity": r["arity"], "nreq": r["nreq"], "hash": r["body_hash"]})
    idx = MinedIndex(docs)
    pickle.dump(idx, open(out, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    print("indexed", len(docs), "functions;", len(idx.post), "words")


def adapt(d, task):
    """Source variants that define task.name with task.params, calling the mined function."""
    head = "\n".join(d["imports"]) + ("\n" if d["imports"] else "")
    code = head + d["code"] + "\n"
    k = len(task.params)
    ps = ", ".join(task.params)
    outs = [code + f"\n\ndef {task.name}({ps}):\n    return {d['name']}({ps})\n"]
    if k == 2:
        outs.append(code + f"\n\ndef {task.name}({ps}):\n    return {d['name']}({task.params[1]}, {task.params[0]})\n")
    if d["name"] == task.name:
        outs = [code]
    return outs


# statement sketches with a retrieved unary function H spliced in (over the first parameter)
SPLICE_SEQ = [
    ("count", "return sum(1 for x in {a} if H(x))"),
    ("filter", "return [x for x in {a} if H(x)]"),
    ("filter_not", "return [x for x in {a} if not H(x)]"),
    ("map", "return [H(x) for x in {a}]"),
    ("sum", "return sum(H(x) for x in {a})"),
    ("first", "for x in {a}:\n        if H(x):\n            return x\n    return None"),
    ("all", "return all(H(x) for x in {a})"),
    ("any", "return any(H(x) for x in {a})"),
    ("maxkey", "return max({a}, key=H)"),
    ("minkey", "return min({a}, key=H)"),
    ("sortkey", "return sorted({a}, key=H)"),
    ("join", "return ''.join(x for x in {a} if H(x))"),
]
SPLICE_INT = [
    ("next", "x = {a} + 1\n    while not H(x):\n        x += 1\n    return x"),
    ("prev", "x = {a}\n    while not H(x):\n        x -= 1\n    return x"),
    ("count_upto", "return sum(1 for x in range(1, {a} + 1) if H(x))"),
    ("list_upto", "return [x for x in range(1, {a} + 1) if H(x)]"),
    ("sum_upto", "return sum(x for x in range(1, {a} + 1) if H(x))"),
    ("nth", "k = 0\n    x = 0\n    while True:\n        x += 1\n        if H(x):\n            k += 1\n            if k == {a}:\n                return x"),
]


def splices(d, task):
    """Candidate programs that call a retrieved unary function inside a statement sketch."""
    if not (d["nreq"] <= 1 <= d["arity"]) or len(task.params) != 1:
        return []
    ex = task.examples[0].args[0]
    forms = SPLICE_INT if type(ex) is int else (SPLICE_SEQ if isinstance(ex, (list, tuple, str)) else [])
    head = "\n".join(d["imports"]) + ("\n" if d["imports"] else "") + d["code"] + "\n\nH = " + d["name"] + "\n"
    a = task.params[0]
    out = []
    for kind, body in forms:
        out.append((kind, head + f"\n\ndef {task.name}({a}):\n    " + body.format(a=a) + "\n"))
    return out


def edits(code, words, limit=12):
    out = []
    for pat, rep, trig in SWAPS:
        if trig & words and re.search(pat, code):
            new = re.sub(pat, rep, code)
            if new != code:
                out.append((new, "swap"))
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return out[:limit]
    nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Constant) and type(n.value) is int and 0 <= n.value <= 100]
    for n in nodes[:4]:
        old = n.value
        for v in (old + 1, old - 1, 0, 1, 2) if old > 2 else (old + 1, 2, 10):
            if v == old or v < 0:
                continue
            n.value = v
            out.append((ast.unparse(tree), "const"))
            n.value = old
    return out[:limit]


class MinedRetriever:
    def __init__(self, index_path, lm_path=None):
        self.idx = pickle.load(open(index_path, "rb"))
        self.lm = pickle.load(open(lm_path, "rb")) if lm_path and os.path.exists(lm_path) else None

    def candidates(self, task, k=30, max_check=220):
        if not task.examples:
            return []
        q = toks(task.description, task.name)
        ws = set(q)
        hits = self.idx.top(q, k + 1, arity=len(task.params))
        cands = []
        own = getattr(task, "source_hash", None)
        for i, sim in hits:
            d = self.idx.docs[i]
            if own and (d["hash"] == own or d["name"] == task.name):
                continue  # a task made from a mined function must not retrieve it (or another copy of it)
            for c in adapt(d, task):
                cands.append({"source": "mined", "ref": d["name"], "sim": round(sim, 3), "code": c,
                              "expr": "mined:" + d["name"]})
            if sim >= 0.25:
                for kind, c in splices(d, task):
                    cands.append({"source": "mined-splice", "ref": d["name"], "sim": round(sim, 3), "code": c,
                                  "expr": f"mined-splice-{kind}:" + d["name"]})
            if sim >= 0.3:
                for e, kind in edits(d["code"], ws):
                    dd = dict(d, code=e)
                    for c in adapt(dd, task)[:1]:
                        cands.append({"source": "mined-" + kind, "ref": d["name"], "sim": round(sim, 3), "code": c,
                                      "expr": f"mined-{kind}:" + d["name"]})
        if self.lm is not None:
            for c in cands:
                bpt = self.lm.bits_per_token(c["code"])
                c["lm_bpt"] = round(bpt, 3) if bpt is not None else None
            # most natural edits first (original functions are always kept)
            orig = [c for c in cands if c["source"] == "mined"]
            ed = sorted((c for c in cands if c["source"] != "mined"),
                        key=lambda c: c.get("lm_bpt") if c.get("lm_bpt") is not None else 99)
            cands = orig + ed
        cands = cands[:max_check]
        if task.bench == "humaneval":
            for c in cands:
                c["code"] = task.prompt.rstrip() + "\n    pass\n\n" + c["code"]
        ok = check(task, [c["code"] for c in cands])
        return [c for c, g in zip(cands, ok) if g]


def check(task, codes):
    if not codes:
        return []
    tests = tasks.example_program(task, "")
    job = json.dumps({"cands": codes, "tests": tests, "secs": 0.5, "total": 10 + 0.2 * len(codes)})
    with tempfile.TemporaryDirectory(prefix="plm-") as d:
        cmd = ["unshare", "-rn", sandbox.PY, "-I", os.path.join(HERE, "check_many.py")]
        try:
            p = subprocess.run(cmd, input=job, capture_output=True, text=True, cwd=d, timeout=120,
                               preexec_fn=sandbox._limits(40), env={"PATH": "/usr/bin:/bin", "HOME": d})
            stdout = p.stdout
        except subprocess.TimeoutExpired as e:
            stdout = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
    prog = stdout.split("@@START@@", 1)[-1].split("\n", 1)[0]
    res = [c == "1" for c in prog]
    return res + [False] * (len(codes) - len(res))


if __name__ == "__main__":
    import sys
    if sys.argv[1] == "index":
        import mined_retrieve  # pickle the class under its module name, not __main__
        mined_retrieve.build_index(sys.argv[2], sys.argv[3])
