"""Round 9: search over statement sequences.

The expression search (synth.py) builds one expression. Many tasks need a few statements: a loop
with a running list, count, sum, string, set or dict; a filter inside the loop; a dict built with
get/setdefault; a helper function or recursion; then a final expression over these values.
This module searches over such statement sequences, bottom-up, with observational equivalence.

Contexts: the visible examples plus a few generated inputs of the same types (gen.py). Every value
the search builds is a vector over all contexts, so programs that agree everywhere are merged and
only the cheapest is kept; the generated inputs keep programs apart that agree on the example.

Stages (each value carries the statement lines that define it):
  A0  iterables: the parameters and cheap expressions over them (sorted(a), a.split(), range(n) ...)
  A1  loop statements over each iterable, with loop variables x / (a, b) / (k, v) / (i, x) / y:
        acc = INIT; for VARS in SRC: [if COND:] UPDATE
      UPDATE is one of: list append / extend, sum (+=), product (*=), count, string concatenation,
      set add, dict assign, dict get-and-add (counts, per-key sums), dict setdefault-append
      (grouping), per-key max/min, first match (early exit). COND and the update's body and key
      are expressions over the loop variables and the parameters, enumerated by synth.Search over
      the loop's element contexts (so each is computed once and reused for every template).
      Helper statements: deep flatten (recursion), all combinations, permutations, digits,
      divisors and prime factors (while loop).
  A2  the same loops over the best statement values of A1 (nested aggregation, then a second loop)
  C   expression search (synth.Search) over the parameters plus the statement values as variables;
      a solution that uses at least one statement value is a candidate program
  D   branches (two or more examples): two programs that each fit some examples and a condition
      from the same bank that separates them: if P: return A / return B

Order: statement templates and iteration forms get costs from a table mined from the local corpora
(data/stmt9_prior.json, `python3.12 stmt9.py prior`): naive Bayes from description words to the
loop skeletons used by the corpus functions; operations get costs from the word prior as in the
expression search. Cheaper programs are enumerated first and kept on ties.

Candidates (source "stmt") are rendered as Python and returned; the caller checks them in the
sandbox on the visible example (mined_retrieve.check), then the ranker and refusal model judge them.
Everything here evaluates only synth's trusted operator table and this module's own accumulators,
under CPU-time limits, as sketch.py does.
"""
import collections
import itertools
import json
import math
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import synth  # noqa: E402

ERR = synth.ERR
PRIOR_FILE = os.environ.get("PLC_STMT9_PRIOR") or os.path.join(HERE, "data", "stmt9_prior.json")
STATS = collections.Counter()

KINDS = ["list", "extend", "sum", "prod", "count", "str", "set", "dict", "dict_sum", "dict_group", "dict_max",
         "dict_min", "first", "argmax", "argmin"]
ITERS = ["each", "pairs", "items", "enum", "range", "words", "nested", "nested_items", "zip"]
HELPERS = ["flatten", "combs", "perms", "digits", "divisors", "pfactors"]
BASE_COST = {"list": 2, "extend": 3, "sum": 2, "prod": 3, "count": 2, "str": 3, "set": 3, "dict": 3, "dict_sum": 3,
             "dict_group": 3, "dict_max": 4, "dict_min": 4, "first": 3, "argmax": 3, "argmin": 3,
             "each": 0, "pairs": 1, "items": 1, "enum": 2, "range": 1, "words": 1, "nested": 2, "nested_items": 2,
             "zip": 2,
             "flatten": 3, "combs": 3, "perms": 4, "digits": 2, "divisors": 3, "pfactors": 3}


# ------------------------------------------------------------------ mined template prior

def skeleton_tokens(code):
    """Loop-skeleton tokens used by a function: accumulator kinds, iteration forms, helpers."""
    import ast
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return set()
    toks = set()
    fnames = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            f = n.func
            nm = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            if nm in fnames:
                toks.add("rec")
            if nm in ("combinations", "combinations_with_replacement"):
                toks.add("combs")
            if nm == "permutations":
                toks.add("perms")
            if nm == "isinstance":
                toks.add("isinstance")
        if isinstance(n, ast.While):
            toks.add("while")
        if not isinstance(n, (ast.For, ast.comprehension)):
            continue
        it, tgt = n.iter, n.target
        if isinstance(it, ast.Call):
            f = it.func
            nm = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            toks.add({"items": "items", "enumerate": "enum", "range": "range", "split": "words",
                      "zip": "zip"}.get(nm, "each"))
        elif isinstance(tgt, ast.Tuple):
            toks.add("pairs")
        else:
            toks.add("each")
        if isinstance(n, ast.comprehension):
            continue
        inner = [m for m in ast.walk(n) if m is not n and isinstance(m, (ast.For, ast.comprehension))]
        if inner:
            toks.add("nested")
        for m in ast.walk(n):
            if isinstance(m, ast.If):
                toks.add("cond")
            if isinstance(m, ast.Return):
                toks.add("first")
            if isinstance(m, ast.Break):
                toks.add("first")
            if isinstance(m, ast.Call) and isinstance(m.func, ast.Attribute):
                a = m.func.attr
                if a == "append":
                    inner_call = m.func.value
                    if isinstance(inner_call, ast.Call) and getattr(inner_call.func, "attr", "") == "setdefault":
                        toks.add("dict_group")
                    else:
                        toks.add("list")
                elif a == "extend":
                    toks.add("extend")
                elif a == "add":
                    toks.add("set")
            if isinstance(m, ast.AugAssign):
                if isinstance(m.op, ast.Add):
                    toks.add("count" if isinstance(m.value, ast.Constant) and m.value.value == 1 else "sum")
                elif isinstance(m.op, ast.Mult):
                    toks.add("prod")
            if isinstance(m, ast.Assign) and isinstance(m.targets[0], ast.Subscript):
                v = m.value
                src = ast.unparse(v) if hasattr(ast, "unparse") else ""
                if ".get(" in src and isinstance(v, ast.BinOp):
                    toks.add("dict_sum")
                elif isinstance(v, ast.Call) and getattr(v.func, "id", "") in ("max", "min"):
                    toks.add("dict_" + v.func.id)
                else:
                    toks.add("dict")
    return toks


def build_prior(out=PRIOR_FILE, extra_docs=None):
    """Naive-Bayes counts of skeleton tokens given description words, from the local corpora (mined
    functions, CodeSearchNet stdlib-only functions, verified programs of MBPP-training and generated
    tasks) and the MBPP training references. Dev and held-out tasks are not used."""
    import pickle
    import prior
    import tasks
    rows = []
    c = pickle.load(open(os.path.join(HERE, "data", "corpus6", "adapt_corpus.pkl"), "rb"))
    for r in c.rows:
        if r["src"] in ("corpus", "verified"):
            rows.append((r["desc"], r["name"], r["code"]))
    for t in tasks.load_train():
        rows.append((t.description, t.name, t._reference))
    for p in (extra_docs or "").split(","):
        if p:
            # self-training: verified statement programs count as documents too
            for line in open(p):
                d = json.loads(line)
                rows.append((d["text"], d.get("name", ""), d["code"]))
    tok_n = collections.Counter()
    word_tok = collections.defaultdict(collections.Counter)
    word_n = collections.Counter()
    n = 0
    for desc, name, code in rows:
        toks = skeleton_tokens(code or "")
        if not toks:
            continue
        ws = prior.words(desc or "", name or "")
        n += 1
        for t in toks:
            tok_n[t] += 1
        for w in ws:
            word_n[w] += 1
            for t in toks:
                word_tok[w][t] += 1
    keep = {w for w, k in word_n.items() if k >= 3}
    json.dump({"n": n, "tok": tok_n, "word": {w: word_n[w] for w in keep},
               "word_tok": {w: dict(word_tok[w]) for w in keep}}, open(out, "w"))
    print("documents with loop skeletons", n, "words", len(keep), dict(tok_n.most_common()))


_PR = []


def _prior_table():
    if not _PR:
        _PR.append(json.load(open(PRIOR_FILE)) if os.path.exists(PRIOR_FILE) else None)
    return _PR[0]


def template_costs(words):
    """Cost of each template / iteration form for this description: base cost adjusted by the
    lift of P(token | words) over P(token) (naive Bayes over the mined table)."""
    tab = _prior_table()
    costs = dict(BASE_COST)
    if not tab:
        return costs, {}
    n = tab["n"]
    lifts = {}
    toks = set(BASE_COST) | {"cond"}
    for t in toks:
        nt = tab["tok"].get(t, 0)
        if nt == 0:
            continue
        base = nt / n
        lo = 0.0
        k = 0
        for w in words:
            wn = tab["word"].get(w)
            if not wn:
                continue
            wt = tab["word_tok"][w].get(t, 0)
            # smoothed P(t | w) against P(t)
            p = (wt + 2 * base) / (wn + 2)
            lo += math.log(p / base)
            k += 1
        lift = math.exp(lo / max(1, math.sqrt(k))) if k else 1.0
        lifts[t] = lift
        adj = 0
        if lift >= 4:
            adj = -2
        elif lift >= 1.8:
            adj = -1
        elif lift <= 0.4:
            adj = 2
        elif lift <= 0.7:
            adj = 1
        if t in costs:
            costs[t] = max(0, costs[t] + adj)
    return costs, lifts


# ------------------------------------------------------------------ values

class SV:
    """A value defined by statements: vals over all contexts, code lines, dependencies."""
    __slots__ = ("name", "vals", "typ", "cost", "lines", "deps", "desc")

    def __init__(self, name, vals, typ, cost, lines, deps=(), desc=""):
        self.name, self.vals, self.typ, self.cost = name, vals, typ, cost
        self.lines, self.deps, self.desc = lines, tuple(deps), desc


def _vt(vals, n_real):
    if any(v is ERR for v in vals[:n_real]):
        return None
    return synth.vectype(vals)


def _match1(v, tgt, cmp):
    if v is ERR:
        return False
    try:
        if cmp == "set":
            return set(v) == set(tgt)
        if cmp == "close":
            return type(v) in (int, float) and abs(v - tgt) <= 1e-3 * max(1, abs(tgt))
        if cmp == "truthy":
            return bool(v)
        if cmp == "falsy":
            return not v
        return v == tgt and type(v) == type(tgt) or (type(v) in (int, float) and type(tgt) in (int, float)
                                                      and type(v) is not bool and type(tgt) is not bool and v == tgt
                                                      and (type(tgt) is float) == (type(v) is float))
    except Exception:
        return False


class Ctx:
    def __init__(self, task, nprobe=5):
        import gen
        self.task = task
        exs = task.examples
        self.n_real = len(exs)
        probes = []
        for a in gen.generate(exs, 4 * nprobe, seed=9, exhaustive=False):
            if any(isinstance(x, (list, tuple, str, dict)) and len(x) < 2 for x in a):
                continue
            probes.append(tuple(a))
            if len(probes) >= nprobe:
                break
        self.args = [tuple(e.args) for e in exs] + probes
        self.ctxs = [dict(zip(task.params, a)) for a in self.args]
        self.n = len(self.ctxs)
        self.targets = [e.out for e in exs]
        self.cmps = [e.cmp for e in exs]

    def fits(self, vals):
        return all(_match1(v, t, c) for v, t, c in zip(vals[:self.n_real], self.targets, self.cmps))


# ------------------------------------------------------------------ iteration sources

def _elements(form, val, val2=None):
    """Loop-variable bindings for one context, or None when the form does not apply."""
    if form == "each":
        if isinstance(val, (list, tuple, str)):
            return [(x,) for x in val]
        if isinstance(val, set):
            try:
                return [(x,) for x in sorted(val)]
            except TypeError:
                return None
        if isinstance(val, dict):
            return [(k,) for k in val]
        return None
    if form == "pairs":
        if isinstance(val, (list, tuple)) and val and all(isinstance(x, (list, tuple)) and len(x) == 2 for x in val):
            return [tuple(x) for x in val]
        return None
    if form == "items":
        return [(k, v) for k, v in val.items()] if isinstance(val, dict) else None
    if form == "enum":
        return [(i, x) for i, x in enumerate(val)] if isinstance(val, (list, tuple, str)) else None
    if form == "range":
        return [(i,) for i in range(val)] if type(val) is int and 0 <= val <= 300 else None
    if form == "words":
        return [(w,) for w in val.split()] if isinstance(val, str) else None
    if form == "nested_items":
        if isinstance(val, (list, tuple)) and val and all(isinstance(x, dict) for x in val):
            return [(k, v) for x in val for k, v in x.items()]
        return None
    if form == "nested":
        if isinstance(val, (list, tuple)) and val and all(isinstance(x, (list, tuple, str)) for x in val):
            return [(y,) for x in val for y in x]
        return None
    if form == "zip":
        if isinstance(val, (list, tuple, str)) and isinstance(val2, (list, tuple, str)):
            return list(zip(val, val2))
        return None
    return None


VARS = {"each": ("x",), "pairs": ("a", "b"), "items": ("k", "v"), "enum": ("i", "x"), "range": ("i",),
        "words": ("w",), "nested": ("y",), "nested_items": ("k", "v"),
        "zip": ("a", "b")}


def _fresh_vars(form, params):
    out = []
    for nm in VARS[form]:
        while nm in params:
            nm += "_"
        out.append(nm)
    return tuple(out)


def _src_code(form, code, code2=None, names=None, params=()):
    if names is not None:
        # rename the template's variables first, then insert the iterable's code
        src = _src_code(form, "@@SRC@@", "@@SRC2@@")
        ren = dict(zip(VARS[form], names))
        if "x" in params and "x" not in ren:
            ren["x"] = "x__"  # the outer variable of the nested forms
        for old, new in ren.items():
            if old != new:
                src = re.sub(r"\b%s\b" % old, new, src)
        return src.replace("@@SRC@@", code).replace("@@SRC2@@", str(code2))
    return {"each": f"for x in {code}:", "pairs": f"for a, b in {code}:", "items": f"for k, v in {code}.items():",
            "enum": f"for i, x in enumerate({code}):", "range": f"for i in range({code}):",
            "words": f"for w in {code}.split():", "nested": f"for x in {code}:\n        for y in x:",
            "nested_items": f"for x in {code}:\n        for k, v in x.items():",
            "zip": f"for a, b in zip({code}, {code2}):"}[form]


# ------------------------------------------------------------------ accumulators

class _Bad(Exception):
    pass


def _agg(kind, P, F, K, idx, E=None):
    """One context's accumulator value. P/F/K are per-element value lists (or None)."""
    if kind == "first":
        for j in idx:
            p = P[j]
            if p is ERR:
                raise _Bad
            if p:
                f = F[j]
                if f is ERR:
                    raise _Bad
                return f
        return None
    if kind in ("argmax", "argmin"):
        best = bv = None
        for j in idx:
            f = F[j]
            if f is ERR:
                raise _Bad
            if bv is None or (f > bv if kind == "argmax" else f < bv):
                best, bv = E[j], f
        return best
    if kind == "count":
        n = 0
        for j in idx:
            p = P[j]
            if p is ERR:
                raise _Bad
            n += bool(p)
        return n
    sel = []
    for j in idx:
        if P is not None:
            p = P[j]
            if p is ERR:
                raise _Bad
            if not p:
                continue
        f = F[j]
        if f is ERR:
            raise _Bad
        if K is not None:
            k = K[j]
            if k is ERR:
                raise _Bad
            sel.append((k, f))
        else:
            sel.append(f)
    if kind == "list":
        return list(sel)
    if kind == "extend":
        out = []
        for f in sel:
            if not isinstance(f, (list, tuple, str)):
                raise _Bad
            out.extend(f)
        return out
    if kind == "sum":
        s = 0
        for f in sel:
            if type(f) not in (int, float):
                raise _Bad
            s += f
        return s
    if kind == "prod":
        s = 1
        for f in sel:
            if type(f) not in (int, float):
                raise _Bad
            s *= f
            if type(s) is int and abs(s) > 10 ** 40:
                raise _Bad
        return s
    if kind == "str":
        s = ""
        for f in sel:
            if type(f) is not str:
                raise _Bad
            s += f
        return s
    if kind == "set":
        return set(sel)
    d = {}
    if kind == "dict":
        for k, f in sel:
            d[k] = f
    elif kind == "dict_sum":
        for k, f in sel:
            if type(f) not in (int, float):
                raise _Bad
            d[k] = d.get(k, 0) + f
    elif kind == "dict_group":
        for k, f in sel:
            d.setdefault(k, []).append(f)
    elif kind in ("dict_max", "dict_min"):
        m = max if kind == "dict_max" else min
        for k, f in sel:
            d[k] = m(d.get(k, f), f)
    return d


# body types each accumulator accepts (None: any)
BODY_TYPES = {"sum": {"int", "float"}, "prod": {"int", "float"}, "str": {"str"}, "extend": {"list", "tuple", "str"},
              "set": {"int", "str", "tuple", "bool", "float"}, "argmax": {"int", "float", "str"},
              "argmin": {"int", "float", "str"}}

INIT = {"list": "[]", "extend": "[]", "sum": "0", "prod": "1", "count": "0", "str": "''", "set": "set()",
        "dict": "{}", "dict_sum": "{}", "dict_group": "{}", "dict_max": "{}", "dict_min": "{}", "first": "None", "argmax": "None",
        "argmin": "None"}


def _update(kind, n, f, k):
    return {"list": f"{n}.append({f})", "extend": f"{n}.extend({f})", "sum": f"{n} += {f}",
            "prod": f"{n} *= {f}", "count": f"{n} += 1", "str": f"{n} += {f}", "set": f"{n}.add({f})",
            "dict": f"{n}[{k}] = {f}", "dict_sum": f"{n}[{k}] = {n}.get({k}, 0) + {f}",
            "dict_group": f"{n}.setdefault({k}, []).append({f})",
            "dict_max": f"{n}[{k}] = max({n}.get({k}, {f}), {f})",
            "dict_min": f"{n}[{k}] = min({n}.get({k}, {f}), {f})",
            "first": f"{n} = {f}"}[kind]


def _render_loop(kind, n, src_line, cond, f, k, elem=None):
    nested = "\n" in src_line
    ind = "        " if not nested else "            "
    lines = [f"    {n} = {INIT[kind]}", "    " + src_line]
    if kind in ("argmax", "argmin"):
        lines.insert(1, f"    {n}_key = None")
        lines.append(f"{ind}if {n}_key is None or {f} {'>' if kind == 'argmax' else '<'} {n}_key:")
        lines.append(f"{ind}    {n}, {n}_key = {elem}, {f}")
        return lines
    if cond is not None:
        lines.append(f"{ind}if {cond}:")
        ind += "    "
    lines.append(ind + _update(kind, n, f, k))
    if kind == "first":
        lines.append(ind + "break")
    return lines


# ------------------------------------------------------------------ helper statements

def _flat(x, depth=0):
    if depth > 30:
        raise _Bad
    out = []
    for y in x:
        if isinstance(y, (list, tuple)):
            out.extend(_flat(y, depth + 1))
        else:
            out.append(y)
    return out


def _helper(name, v):
    if name == "flatten":
        if not isinstance(v, (list, tuple)) or not any(isinstance(y, (list, tuple)) for y in v):
            raise _Bad
        return _flat(v)
    if name == "combs":
        if not isinstance(v, (list, tuple, str)) or len(v) > 10:
            raise _Bad
        return [list(c) for r in range(len(v) + 1) for c in itertools.combinations(v, r)]
    if name == "perms":
        if not isinstance(v, (list, tuple, str)) or len(v) > 6:
            raise _Bad
        return [list(c) for c in itertools.permutations(v)]
    if type(v) is not int or v < 0 or v > 10 ** 7:
        raise _Bad
    if name == "digits":
        return [int(c) for c in str(v)]
    if name == "divisors":
        if v > 10 ** 5:
            raise _Bad
        return [d for d in range(1, v + 1) if v % d == 0]
    if name == "pfactors":
        out, d, n = [], 2, v
        while d * d <= n:
            while n % d == 0:
                out.append(d)
                n //= d
            d += 1
        if n > 1:
            out.append(n)
        return out
    raise _Bad


HELPER_CODE = {
    "flatten": ["    def _flat(s):", "        out = []", "        for y in s:",
                "            if isinstance(y, (list, tuple)):", "                out.extend(_flat(y))",
                "            else:", "                out.append(y)", "        return out", "    {n} = _flat({a})"],
    "combs": ["    {n} = []", "    for _r in range(len({a}) + 1):", "        for _c in itertools.combinations({a}, _r):",
              "            {n}.append(list(_c))"],
    "perms": ["    {n} = [list(c) for c in itertools.permutations({a})]"],
    "digits": ["    {n} = [int(c) for c in str({a})]"],
    "divisors": ["    {n} = [d for d in range(1, {a} + 1) if {a} % d == 0]"],
    "pfactors": ["    {n} = []", "    _m, _d = {a}, 2", "    while _d * _d <= _m:", "        while _m % _d == 0:",
                 "            {n}.append(_d)", "            _m //= _d", "        _d += 1", "    if _m > 1:",
                 "        {n}.append(_m)"],
}


# ------------------------------------------------------------------ the search

class StmtSearch:
    def __init__(self, task, costs, consts, budget, words=()):
        self.task = task
        self.cx = Ctx(task)
        self.costs = costs
        self.consts = consts
        self.t_end = time.process_time() + budget
        self.budget = budget
        self.tc, self.lifts = template_costs(words)
        self.seen = {}
        for p in task.params:
            vals = tuple(c[p] for c in self.cx.ctxs)
            self.seen[synth.key_of(synth.vectype(vals), vals)] = p
        self.svs = []
        self.solutions = []  # (cost, code, desc)
        self.extra_consts = []
        tg = [t for t in self.cx.targets if type(t) is str]
        if tg:
            ins = "".join(repr(a) for a in self.cx.args[:self.cx.n_real])
            chars = sorted({ch for t in tg for ch in t if not ch.isalnum() and ch not in ins})
            known = {c for c, _ in consts}
            self.extra_consts = [(ch, 2) for ch in chars[:3] if ch not in known]
        self.nbuilt = 0
        self.k = 0

    def left(self):
        return self.t_end - time.process_time()

    def _name(self):
        self.k += 1
        return f"s{self.k}"

    def add(self, vals, cost, lines_fn, deps, desc):
        """Keep a new statement value if its behaviour is new (observational equivalence)."""
        self.nbuilt += 1
        typ = _vt(vals, self.cx.n_real)
        if typ is None or typ == "none":
            return None
        if all(v is ERR for v in vals[self.cx.n_real:]) and self.cx.n > self.cx.n_real:
            return None
        key = synth.key_of(typ, vals)
        old = self.seen.get(key)
        if old is not None and (isinstance(old, str) or old.cost <= cost):
            return None
        name = self._name()
        sv = SV(name, vals, typ, cost, lines_fn(name), deps, desc)
        self.seen[key] = sv
        self.svs.append(sv)
        if self.cx.fits(vals) and not self._const(vals):
            self.solutions.append((cost, sv, None))
        return sv

    def relevance(self, sv):
        """2 if every example's answer is an element / item / key / value of this value, 1 if the
        answer's own elements all are, else 0: a cheap sign that one more loop (a selection or an
        aggregate over it) reaches the answer."""
        score = 2
        for v, tg in zip(sv.vals[:self.cx.n_real], self.cx.targets):
            try:
                items = list(v.items()) + list(v.keys()) + list(v.values()) if isinstance(v, dict) else list(v)
                if tg in items:
                    continue
                if isinstance(tg, (list, tuple, set)) and tg and all(x in items for x in tg):
                    score = min(score, 1)
                    continue
            except TypeError:
                pass
            return 0
        return score

    def _const(self, vals):
        ok = [repr(v) for v in vals if v is not ERR]
        return len(ok) > self.cx.n_real and len(set(ok)) == 1

    # ---------------------------------------------------------- iterables
    def iterables(self, budget):
        """(code, vals, cost, deps) of sequence/dict/int values to loop over."""
        out = []
        for p in self.task.params:
            vals = tuple(c[p] for c in self.cx.ctxs)
            out.append((p, vals, 0, ()))
        ps = self.task.params
        if len(ps) >= 2 and len({synth.vectype(tuple(c[p] for c in self.cx.ctxs)) for p in ps}) == 1:
            for order, oc in ((ps, 1), (ps[::-1], 2)):
                vals = tuple(tuple(c[p] for p in order) for c in self.cx.ctxs)
                out.append(("(" + ", ".join(order) + ")", vals, oc, ()))
        if budget > 0.05:
            s = synth.Search(self.cx.ctxs, [(p, 1) for p in self.task.params], self.consts, self.costs,
                             target=None, max_cost=3, deadline=time.process_time() + budget, max_terms=4000,
                             n_real=self.cx.n_real)
            try:
                s.run(stop_on_solution=False)
            except synth.Budget:
                pass
            extra = []
            for t in s.all_terms():
                if not t.uses or t.expr in self.task.params or t.cost < 2:
                    continue
                if t.typ not in ("list", "tuple", "str", "dict", "set", "int"):
                    continue
                if any(v is ERR for v in t.vals[:self.cx.n_real]):
                    continue
                extra.append((t.cost, t.expr, t.vals))
            extra.sort(key=lambda z: z[0])
            for c, e, v in extra[:6]:
                out.append((e, v, c, ()))
        return out

    # ---------------------------------------------------------- loops
    def pairs(self, srcs):
        """Applicable (iterable, iteration form) pairs, cheapest first."""
        out = []
        for code, vals, scost, deps in srcs:
            for form in ITERS:
                if form == "zip":
                    continue
                els = []
                ok = True
                for ci, v in enumerate(vals):
                    e = None if v is ERR else _elements(form, v)
                    if e is None or len(e) > 60:
                        if ci < self.cx.n_real:
                            ok = False
                            break
                        e = None
                    els.append(e)
                if not ok or not any(els[:self.cx.n_real]):
                    continue
                out.append((scost + self.tc.get(form, 2), form, code, els, deps))
        out.sort(key=lambda z: z[0])
        return out

    def loops(self, pairs, t_stop, level=1, min_slice=0.12):
        # time share halves with every unit of cost, so the plain parameters get most of it
        w = [0.6 ** p[0] for p in pairs]
        for k, (cost, form, code, els, deps) in enumerate(pairs):
            now = time.process_time()
            if now > t_stop or self.left() <= 0:
                return
            sl = max(min_slice, (t_stop - now) * w[k] / sum(w[k:]))
            self._loop_form(form, code, els, cost, deps, min(t_stop, now + sl), level)

    def _loop_form(self, form, code, els, fcost, deps, t_stop, level):
        names = _fresh_vars(form, self.task.params)
        ectx, spans = [], []
        for ci, e in enumerate(els):
            lo = len(ectx)
            if e is not None and ci >= self.cx.n_real and len(ectx) + len(e) > 150:
                e = None  # element search cost grows with the elements: probes only while small
            if e is not None:
                for binding in e:
                    d = dict(self.cx.ctxs[ci])
                    d.update(zip(names, binding))
                    ectx.append(d)
            spans.append(None if e is None else range(lo, len(ectx)))
        if not ectx or len(ectx) > 400:
            return
        E = [tuple(d[nm] for nm in names) if len(names) > 1 else d[names[0]] for d in ectx]
        elem = "(" + ", ".join(names) + ")" if len(names) > 1 else names[0]
        variables = [(nm, 1) for nm in names] + [(p, 2) for p in self.task.params if p not in names]
        derived = []
        for nm in names:
            vs = tuple(d[nm] for d in ectx)
            if synth.vectype(vs) is None and all(type(v) in (int, float, str) for v in vs):
                # mixed str / number elements: their str() is a variable of its own
                dn = f"str({nm})"
                for d in ectx:
                    d[dn] = str(d[nm])
                variables.append((dn, 1))
                derived.append(dn)
        sub = min(max(0.05, (t_stop - time.process_time()) * 0.3), 1.0)
        s = synth.Search(ectx, variables, self.consts + self.extra_consts, self.costs, target=None,
                         max_cost=4 if level == 1 else 3, deadline=time.process_time() + sub, max_terms=4000)
        try:
            s.run(stop_on_solution=False)
        except synth.Budget:
            pass
        loopvars = set(names) | set(derived)
        terms = [t for t in s.all_terms() if t.uses & loopvars]
        have = {t.expr for t in terms}
        for nm in names:
            # loop variables with mixed types (e.g. str or None) are not synth terms: add them raw,
            # with the two usual tests
            if nm not in have:
                vals = tuple(c[nm] for c in ectx)
                terms.append(synth.Term(nm, vals, "any", 1, frozenset([nm])))
                if any(v is None for v in vals):
                    terms.append(synth.Term(f"({nm} is not None)", tuple(v is not None for v in vals), "bool", 2,
                                            frozenset([nm])))
                    terms.append(synth.Term(f"bool({nm})", tuple(bool(v) for v in vals), "bool", 2, frozenset([nm])))
        terms.sort(key=lambda t: t.cost)
        conds = [t for t in terms if t.typ == "bool" and not _const_vals(t.vals)][:80]
        bodies = [t for t in terms if t.typ in ("int", "float", "str", "list", "tuple", "bool", "any")][:80]
        keys = [t for t in terms if t.typ in ("int", "str", "tuple", "bool", "any") and t.cost <= 2][:4]
        one = synth.Term("1", (1,) * len(ectx), "int", 0)
        cond_cost = self.tc.get("cond", 1)
        src_line = _src_code(form, code, names=names, params=self.task.params)
        combos = []
        kinds = sorted(KINDS, key=lambda k: self.tc.get(k, 9))
        for kind in kinds:
            kc = self.tc.get(kind, 3)
            if kind == "count":
                for P in conds:
                    combos.append((fcost + kc + P.cost, kind, P, one, None))
                continue
            Ps = [None] + conds
            if kind.startswith("dict"):
                Fs = ([one] if kind == "dict_sum" else []) + bodies[:12]
                Ks = keys if form != "items" else [t for t in keys if t.expr == names[0]] or keys
                for P in Ps[:40]:
                    for F in Fs:
                        for K in Ks[:3]:
                            if K is F:
                                continue
                            combos.append((fcost + kc + F.cost + K.cost + (0 if P is None else P.cost + cond_cost),
                                           kind, P, F, K))
                continue
            if kind == "first":
                Ps = conds
            if kind in ("argmax", "argmin"):
                Ps = [None]
            ok_t = BODY_TYPES.get(kind)
            Fs = [F for F in bodies if ok_t is None or F.typ in ok_t]
            for P in Ps:
                for F in Fs:
                    combos.append((fcost + kc + F.cost + (0 if P is None else P.cost + cond_cost), kind, P, F, None))
        # interleave the kinds (blocks of 8 cheapest per kind in turn), so a rare accumulator such as a
        # per-key sum is tried early, not after thousands of cheap maps
        combos.sort(key=lambda z: z[0])
        rank = collections.Counter()
        keyed = []
        for z in combos:
            keyed.append((rank[z[1]] // 8, z[0], len(keyed), z))
            rank[z[1]] += 1
        keyed.sort(key=lambda q: q[:3])
        combos = [q[3] for q in keyed]
        STATS["combos"] += len(combos)
        import sketch
        nr = self.cx.n_real
        store = collections.Counter()  # intermediate values kept, per accumulator kind
        store_max = 16 if level == 1 else 6
        for n_done, (cost, kind, P, F, K) in enumerate(combos):
            if n_done % 256 == 0 and (time.process_time() > t_stop or self.left() <= 0):
                break
            Pv, Kv = (P.vals if P else None), (K.vals if K else None)
            # fast path: the visible examples first; the full vector only for fits and for the
            # cheapest values, which are kept as intermediate statements
            try:
                ex = [_agg(kind, Pv, F.vals, Kv, spans[ci], E) for ci in range(nr)]
            except (_Bad, TypeError, ValueError, OverflowError):
                continue
            fit = all(_match1(v, t, c) for v, t, c in zip(ex, self.cx.targets, self.cx.cmps))
            if not fit and store[kind] >= store_max:
                continue
            vals = list(ex)
            try:
                with sketch._limit(0.05):
                    for ci in range(nr, len(spans)):
                        sp = spans[ci]
                        if sp is None:
                            vals.append(ERR)
                            continue
                        try:
                            vals.append(_agg(kind, Pv, F.vals, Kv, sp, E))
                        except (_Bad, TypeError, ValueError, OverflowError):
                            vals.append(ERR)
            except sketch._Slow:
                continue
            sv = self.add(tuple(vals), cost, lambda n, kind=kind, P=P, F=F, K=K: _render_loop(
                kind, n, src_line, P.expr if P else None, F.expr, K.expr if K else None, elem), deps,
                f"{kind}/{form}")
            if sv is not None and not fit:
                store[kind] += 1

    def helpers(self, srcs):
        for code, vals, scost, deps in srcs:
            for h in HELPERS:
                out = []
                try:
                    for ci, v in enumerate(vals):
                        try:
                            out.append(_helper(h, v) if v is not ERR else ERR)
                        except (_Bad, TypeError, ValueError, RecursionError):
                            if ci < self.cx.n_real:
                                raise _Bad
                            out.append(ERR)
                except _Bad:
                    continue
                self.add(tuple(out), scost + self.tc.get(h, 3),
                         lambda n, h=h, code=code: [ln.format(n=n, a=code) for ln in HELPER_CODE[h]], deps, h)

    # ---------------------------------------------------------- final expression stage
    def final(self, budget, top=40):
        tt = synth.vectype(tuple(self.cx.targets))
        pool = sorted(self.svs, key=lambda s: s.cost)
        chosen = []
        for sv in pool:
            if sv.typ == tt or sv.typ in ("list", "dict", "tuple", "set", "str", "int"):
                chosen.append(sv)
            if len(chosen) >= top:
                break
        if not chosen:
            return None
        ctxs = [dict(c) for c in self.cx.ctxs]
        for sv in chosen:
            for i, c in enumerate(ctxs):
                c[sv.name] = sv.vals[i]
        variables = [(p, 1) for p in self.task.params] + [(sv.name, max(1, min(5, sv.cost // 3))) for sv in chosen]
        cmps = set(self.cx.cmps)
        cmp = cmps.pop() if len(cmps) == 1 else "eq"
        s = synth.Search(ctxs, variables, self.consts + self.extra_consts, self.costs, target=tuple(self.cx.targets),
                         cmp=cmp, max_cost=7, deadline=time.process_time() + budget, max_terms=40000,
                         n_real=self.cx.n_real)
        try:
            # higher-order forms (max by key, map, filter) over the statement values too
            clean = [sv for sv in chosen if not any(v is ERR for v in sv.vals)][:12]
            try:
                synth.add_hofs(s, [(sv.name, 1) for sv in clean] + [(p, 1) for p in self.task.params],
                               dict(synth.HOFS), self.consts, 1, set(self.task.params), sub_time=budget * 0.1,
                               deadline=time.process_time() + budget * 0.3)
            except (TypeError, ValueError, KeyError, AttributeError):
                pass
            s.run(stop_on_solution=True, extra_after=1)
        except synth.Budget:
            pass
        byname = {sv.name: sv for sv in chosen}
        for t in s.solutions:
            used = [byname[u] for u in t.uses if u in byname]
            if not used:
                continue
            if s._constant(t):
                continue
            self.solutions.append((t.cost + sum(u.cost for u in used), t, used))
        return s

    def branches(self, s, limit=4):
        """Two or more examples: if P: return A / return B, where A and B each fit some examples."""
        n = self.cx.n_real
        if n < 2 or s is None:
            return
        terms = list(s.all_terms())
        fit = []
        for t in terms:
            m = tuple(_match1(v, tg, c) for v, tg, c in zip(t.vals[:n], self.cx.targets, self.cx.cmps))
            if any(m) and not all(m):
                fit.append((t, m))
        fit.sort(key=lambda z: z[0].cost)
        fit = fit[:200]
        conds = [t for t in terms if t.typ == "bool" and not _const_vals(t.vals)][:300]
        found = 0
        for i, (A, ma) in enumerate(fit):
            for B, mb in fit[i + 1:]:
                if not all(x or y for x, y in zip(ma, mb)):
                    continue
                for P in conds:
                    pv = P.vals[:n]
                    if any(v is ERR for v in pv):
                        continue
                    if all((ma[j] if pv[j] else mb[j]) for j in range(n)):
                        self.solutions.append((A.cost + B.cost + P.cost + 2, ("if", P, A, B), None))
                        found += 1
                        break
                if found >= limit or self.left() <= 0:
                    return


def _const_vals(vals):
    ok = [repr(v) for v in vals if v is not ERR]
    return len(set(ok)) <= 1


def _closure(svs_by_name, roots):
    order, seen = [], set()

    def visit(sv):
        if sv.name in seen:
            return
        seen.add(sv.name)
        for d in sv.deps:
            if d in svs_by_name:
                visit(svs_by_name[d])
        order.append(sv)
    for r in roots:
        visit(r)
    return order


def _header(task):
    import solve
    if task.bench == "humaneval":
        return task.prompt.rstrip() + "\n" + f"    {solve.IMPORTS}\n"
    return f"def {task.name}({', '.join(task.params)}):\n    {solve.IMPORTS}\n"


def render(task, byname, sol):
    cost, t, used = sol
    if isinstance(t, SV):
        body = [ln for sv in _closure(byname, [t]) for ln in sv.lines] + [f"    return {t.name}"]
        expr = t.desc
    elif isinstance(t, tuple) and t[0] == "if":
        _, P, A, B = t
        roots = [byname[u] for x in (P, A, B) for u in x.uses if u in byname]
        body = [ln for sv in _closure(byname, roots) for ln in sv.lines]
        body += [f"    if {P.expr}:", f"        return {A.expr}", f"    return {B.expr}"]
        expr = f"if {P.expr}: {A.expr} else {B.expr}"
    else:
        body = [ln for sv in _closure(byname, used) for ln in sv.lines] + [f"    return {t.expr}"]
        expr = t.expr
    descs = ",".join(sorted({sv.desc for sv in _closure(byname, used or ([t] if isinstance(t, SV) else []))}))
    return _header(task) + "\n".join(body) + "\n", f"stmt[{descs}]:{expr}"[:300]


def candidates(task, budget=6.0, prior=None, nmax=12, check=True):
    """Statement-sequence candidates that pass the visible example in the sandbox."""
    if not task.examples or not task.params:
        return []
    import solve
    t0 = time.process_time()
    costs, pconsts = {}, {}
    if prior is not None:
        costs, pconsts, _, _ = prior.costs_for(task)
    consts = solve.constants_for(task, pconsts)
    import prior as _prior
    ws = _prior.words(task.description, task.name)
    S = StmtSearch(task, costs, consts, budget, ws)
    try:
        srcs = S.iterables(min(0.4, budget * 0.08))
        S.helpers(srcs[:len(task.params) + 3])
        S.loops(S.pairs(srcs), time.process_time() + budget * 0.5)
        # level 2: loop again over the cheapest collection-valued statement values
        # (the cheapest of each statement kind, so a per-key aggregate is not crowded out by cheap maps)
        lvl1, kinds_seen, types_seen = [], collections.Counter(), collections.Counter()
        quota = {"dict": 5, "list": 7, "tuple": 2}
        for sv in sorted([sv for sv in S.svs if sv.typ in quota], key=lambda s: (-S.relevance(s), s.cost)):
            kd = sv.desc.split("/")[0]
            if kinds_seen[kd] >= 3 or types_seen[sv.typ] >= quota[sv.typ]:
                continue
            kinds_seen[kd] += 1
            types_seen[sv.typ] += 1
            lvl1.append(sv)
        if os.environ.get("STMT9_DEBUG"):
            print("level-1 values", len(S.svs), "t", round(time.process_time() - t0, 2), file=sys.stderr)
            for sv in lvl1:
                print("   ", sv.cost, sv.desc, repr(sv.vals[0])[:70], file=sys.stderr)
        S.loops(S.pairs([(sv.name, sv.vals, max(0, sv.cost // 2 - 3 * S.relevance(sv)), (sv.name,))
                         for sv in lvl1])[:18],
                time.process_time() + budget * 0.15, level=2, min_slice=0.04)
        s = S.final(max(0.2, S.left() * 0.8))
        if S.left() > 0.1:
            S.branches(s)
    except MemoryError:
        import memwatch
        memwatch.hit("stmt")
    except (synth.Budget, RecursionError):
        pass
    STATS["svs"] += len(S.svs)
    STATS["built"] += S.nbuilt
    byname = {sv.name: sv for sv in S.svs}
    sols = sorted(S.solutions, key=lambda z: z[0])
    out, seen = [], set()
    for sol in sols:
        try:
            code, expr = render(task, byname, sol)
        except Exception:
            continue
        if code in seen:
            continue
        seen.add(code)
        out.append({"source": "stmt", "expr": expr, "cost": sol[0], "code": code})
        if len(out) >= nmax * 2:
            break
    STATS["time"] += time.process_time() - t0
    if check and out:
        import mined_retrieve
        ok = mined_retrieve.check(task, [c["code"] for c in out])
        out = [c for c, g in zip(out, ok) if g]
    return out[:nmax]


if __name__ == "__main__":
    if sys.argv[1] == "prior":
        build_prior(sys.argv[2] if len(sys.argv) > 2 else PRIOR_FILE, sys.argv[3] if len(sys.argv) > 3 else None)
    elif sys.argv[1] == "try":
        import prior as _p
        import tasks
        pr = _p.Prior.load()
        ts = {t.task_id: t for t in tasks.load(sys.argv[2])}
        for i in sys.argv[3].split(","):
            t = ts[i]
            t0 = time.process_time()
            cs = candidates(t, float(sys.argv[4]) if len(sys.argv) > 4 else 6.0, pr)
            print(t.task_id, t.description.split("\n")[0][:80], round(time.process_time() - t0, 2), len(cs))
            for c in cs[:5]:
                print("   ", c["cost"], c["expr"][:140])
        print(dict(STATS))
