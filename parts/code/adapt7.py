"""Retrieve and adapt: turn near-miss functions from every corpus into candidates.

Corpus (one list of functions): the mined local corpus and CodeSearchNet functions that only need the
stdlib (data/corpus6/index6.pkl), CoNaLa one-expression snippets (their free variables become
parameters), and the system's own verified programs (learned documents). APPS and CodeContests are
stdin/stdout programs, not functions; they only feed the word prior.

Retrieval: BM25 over descriptions gives 300 hits; they are re-ranked by BM25 plus how well the
function's operations fit the word->operation prior for this task, and the 30 best are adapted.

Edit operators (a chain of at most two, fewer first, each chain recorded on the candidate):
  sig:perm     reorder the arguments                 sig:pack     f(args) -> f([a, b])
  sig:unpack   f(x) where x is a list -> f(*x)      sig:drop     ignore a trailing extra argument
  ret:<type>   adapt the return value to the example's output type (list, tuple, bool, int, str, set)
  swap         swap one operation for the one the description names (max/min, upper/lower, ...)
  const        change a literal to a number the description mentions
  post:<op>    compose with one known operation after (sorted, len, sum, max, min, set, reverse, abs)
  pre:<op>     compose with one known operation before (sorted, list, str, split, reverse)
Post/pre operations are ordered by the prior's probability for the task. Every candidate is run on
the task's example in the sandbox; only those that pass are kept.

usage: python3.12 adapt7.py build OUT.pkl [DOCS.jsonl]   (corpus + index; verified documents default: round 6)
       python3.12 adapt7.py pool POOL.jsonl OUT.jsonl   (add labelled adapted candidates; dev/training)
"""
import ast
import itertools
import json
import math
import os
import pickle
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prior  # noqa: E402

POST = [("sorted", "sorted({})", "sorted"), ("sortedrev", "sorted({}, reverse=True)", "sortedrev"),
        ("len", "len({})", "len"), ("sum", "sum({})", "sum"), ("max", "max({})", "max"), ("min", "min({})", "min"),
        ("set", "sorted(set({}))", "sortedset"), ("rev", "list({})[::-1]", "rev"), ("abs", "abs({})", "abs")]
PRE = [("sorted", "sorted({})", "sorted"), ("list", "list({})", "list"), ("str", "str({})", "str"),
       ("split", "{}.split()", "split"), ("rev", "{}[::-1]", "rev")]
RET = {"list": ["list({})"], "tuple": ["tuple({})"], "bool": ["bool({})"], "int": ["int({})", "len({})"],
       "str": ["str({})", "''.join(map(str, {}))"], "set": ["set({})"], "float": ["float({})"]}


class Corpus:
    def __init__(self, rows):
        self.rows = rows
        self.post = {}
        self.dl = []
        for i, r in enumerate(rows):
            ws = list(prior.words(r["desc"], r["name"]))
            self.dl.append(len(ws))
            for w in set(ws):
                self.post.setdefault(w, []).append(i)
        self.avg = sum(self.dl) / max(1, len(rows))

    def bm25(self, ws, k=300):
        N = len(self.rows)
        sc = {}
        for w in set(ws):
            p = self.post.get(w, [])
            if not p or len(p) > 0.15 * N:
                continue
            idf = math.log(1 + (N - len(p) + 0.5) / (len(p) + 0.5))
            for i in p:
                sc[i] = sc.get(i, 0.0) + idf * 2.2 / (1 + 1.2 * (0.25 + 0.75 * self.dl[i] / self.avg))
        return sorted(sc.items(), key=lambda kv: -kv[1])[:k]


def _fn_info(code):
    try:
        t = ast.parse(code)
    except SyntaxError:
        return None
    fns = [n for n in t.body if isinstance(n, ast.FunctionDef)]
    if not fns:
        return None
    f = fns[-1]
    return f.name, len(f.args.args), len(f.args.args) - len(f.args.defaults)


def build(out, docs=None):
    rows = []
    idx6 = pickle.load(open(os.path.join(HERE, "data", "corpus6", "index6.pkl"), "rb"))
    for d in idx6.docs:
        rows.append({"desc": d["desc"], "name": d["name"], "code": "\n".join(d["imports"]) + ("\n" if d["imports"] else "")
                     + d["code"], "fn": d["name"], "arity": d["arity"], "nreq": d["nreq"], "src": "corpus"})
    import conala_retrieve  # noqa: F401
    cidx = pickle.load(open(os.path.join(HERE, "data", "corpus6", "conala_index.pkl"), "rb"))
    for r in cidx.rows:
        params = [f"p{i}" for i in range(len(r["free"]))]
        body = ast.unparse(conala_retrieve._Rename(dict(zip(r["free"], params))).visit(
            ast.parse(r["snippet"], mode="eval")).body)
        imp = "".join(f"import {m}\n" for m in r["mods"])
        rows.append({"desc": r["intent"], "name": "", "code": imp + f"def _cn({', '.join(params)}):\n    return {body}\n",
                     "fn": "_cn", "arity": len(params), "nreq": len(params), "src": "conala"})
    for line in open(docs or os.path.join(HERE, "data", "learned_docs6.jsonl")):
        d = json.loads(line)
        info = _fn_info(d["code"])
        if info:
            rows.append({"desc": d["text"], "name": info[0], "code": d["code"], "fn": info[0], "arity": info[1],
                         "nreq": info[2], "src": "verified", "key": d.get("key")})
    for r in rows:
        try:
            r["ops"] = sorted(prior.code_features(r["code"])[0])
        except Exception:
            r["ops"] = []
    c = Corpus(rows)
    pickle.dump(c, open(out, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    print("corpus", len(rows), {s: sum(r["src"] == s for r in rows) for s in ("corpus", "conala", "verified")})


_C = []
_P = []


def corpus():
    if not _C:
        p = os.environ.get("PLC_ADAPT_CORPUS", "")
        _C.append(pickle.load(open(p, "rb")) if p and os.path.exists(p) else None)
    return _C[0]


def _prior():
    if not _P:
        _P.append(prior.Prior.load())
    return _P[0]


def out_type(task):
    import verify
    t = verify.tsig(task.examples[0].out)
    return t.split("[")[0]


def sig_variants(row, task):
    """(call expression using the task's params, edit list) for the retrieved function."""
    k, a, nreq = len(task.params), row["arity"], row["nreq"]
    ps, fn = task.params, row["fn"]
    out = []
    if nreq <= k <= a:
        for perm in itertools.permutations(ps):
            out.append((f"{fn}({', '.join(perm)})", [] if list(perm) == ps else ["sig:perm"]))
            if len(out) >= 6:
                break
    ex = task.examples[0].args
    if a == 1 and k > 1:
        out.append((f"{fn}([{', '.join(ps)}])", ["sig:pack"]))
    if k == 1 and a > 1 and isinstance(ex[0], (list, tuple)) and nreq <= len(ex[0]) <= a:
        out.append((f"{fn}(*{ps[0]})", ["sig:unpack"]))
    if k > a >= max(1, nreq):
        out.append((f"{fn}({', '.join(ps[:a])})", ["sig:drop"]))
    return out


SWAPS = None


def code_edits(row, words, consts):
    """(code, edits) with one edit inside the function body: swap or const."""
    global SWAPS
    if SWAPS is None:
        import mined_retrieve
        SWAPS = mined_retrieve.SWAPS
    out = []
    code = row["code"]
    for pat, rep, trig in SWAPS:
        if trig & words and re.search(pat, code):
            new = re.sub(pat, rep, code)
            if new != code:
                out.append((new, ["swap"]))
    nums = [c for c in consts if type(c) is int and 2 <= c <= 10 ** 6][:3]
    if nums:
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return out
        lits = [n for n in ast.walk(tree) if isinstance(n, ast.Constant) and type(n.value) is int][:4]
        for n in lits:
            old = n.value
            for v in nums:
                if v != old:
                    n.value = v
                    out.append((ast.unparse(tree), ["const"]))
                    n.value = old
    return out


def candidates(task, k=30, max_check=400, exclude_key=None):
    C = corpus()
    if C is None or not task.examples:
        return []
    import solve
    import mined_retrieve
    ws = prior.words(task.description, task.name)
    P = _prior()
    pr = P.probs(ws)
    base = P.base_probs()
    hits = C.bm25(ws, 300)
    scored = []
    for i, s in hits:
        r = C.rows[i]
        if exclude_key and r.get("key") == exclude_key:
            continue
        if r.get("name") == task.name and (getattr(task, "source_hash", None) or task.split in ("dev", "train")):
            # a same-named function may be this task's own reference (dev references are training data and
            # reach the verified documents through retrieval): leave it out when measuring on dev/training
            continue
        fit = sum(math.log(max(1e-4, pr.get(o, 0.01)) / max(1e-4, base.get(o, 0.01))) for o in r["ops"]) / max(1, len(r["ops"]))
        scored.append((s + 0.5 * fit, i))
    scored.sort(reverse=True)
    consts = [c for c, _ in solve.constants_for(task)]
    ot = out_type(task)
    ret_wraps = RET.get(ot, [])
    posts = sorted(POST, key=lambda p: -pr.get(p[2], 0.0))[:3]
    pres = sorted(PRE, key=lambda p: -pr.get(p[2], 0.0))[:2]
    head = task.prompt.rstrip() + "\n    pass\n\n" if task.bench == "humaneval" else ""
    cands = []
    for score, i in scored[:k]:
        r = C.rows[i]
        bodies = [(r["code"], [])] + code_edits(r, set(ws), consts)
        fn_new = "_r_" + r["fn"]
        for body, e1 in bodies:
            # rename the retrieved function, so a same-named task function cannot call itself
            body = re.sub(r"\b%s\b" % re.escape(r["fn"]), fn_new, body)
            for call, e2 in sig_variants(dict(r, fn=fn_new), task):
                chains = [(call, [])]
                chains += [(w.format(call), [f"ret:{ot}"]) for w in ret_wraps]
                chains += [(p[1].format(call), [f"post:{p[0]}"]) for p in posts]
                if len(task.params) == 1:
                    chains += [(call.replace(f"({task.params[0]}", "(" + p[1].format(task.params[0]), 1),
                                [f"pre:{p[0]}"]) for p in pres]
                for expr, e3 in chains:
                    edits = e1 + e2 + e3
                    if len(edits) > 2:
                        continue
                    code = head + body + f"\n\n\ndef {task.name}({', '.join(task.params)}):\n    return {expr}\n"
                    cands.append({"source": "adapt", "ref": r.get("key") or r["name"] or r["desc"][:60],
                                  "sim": round(score, 3), "code": code, "edits": edits,
                                  "expr": "adapt[" + ",".join(edits) + "]:" + (r["name"] or r["src"])})
    cands.sort(key=lambda c: (len(c["edits"]), -c["sim"]))
    seen, uniq = set(), []
    for c in cands:
        if c["code"] not in seen:
            seen.add(c["code"])
            uniq.append(c)
    uniq = uniq[:max_check]
    ok = mined_retrieve.check(task, [c["code"] for c in uniq])
    return [c for c, g in zip(uniq, ok) if g]


def pool_main(src, out):
    import pool
    import rank_fit
    T = rank_fit.task_index()
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["key"] for l in open(out)}
    before = after = n = 0
    with open(out, "a") as fh:
        for line in open(src):
            r = json.loads(line)
            if r["key"] in done:
                continue
            t = T[r["key"]]
            have = {c["code"] for c in r["cands"]}
            try:
                ac = [c for c in candidates(t, exclude_key=r["key"]) if c["code"] not in have]
            except Exception:
                ac = []
            for c, ok in zip(ac, pool.label(t, [c["code"] for c in ac])):
                c["passed"] = ok
            b = any(c.get("passed") for c in r["cands"])
            a = b or any(c["passed"] for c in ac)
            n += 1
            before += b
            after += a
            r["cands"] = r["cands"] + ac
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"{n} {r['key']} adapted={len(ac)} pass={sum(c['passed'] for c in ac)} oracle {before}->{after}",
                  flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        import adapt7
        adapt7.build(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    elif sys.argv[1] == "pool":
        pool_main(sys.argv[2], sys.argv[3])
