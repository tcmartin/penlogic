"""Multi-statement programs from small statement sketches.

Each sketch is a fixed statement skeleton with holes. Holes are filled by the
expression search (synth.Search), and where possible the examples are first
turned into examples for the hole itself ("witnesses"), so the hole search is
an ordinary example-driven search:

  next_search   k = n + 1; while not P(k): k += 1; return k
                P(out) is True and P(v) is False for n < v < out
  prev_search   k = n; while not P(k): k -= 1; return k
  first_match   for i, x in enumerate(a): if P(x): return x (or i); return D
                P is False before the first occurrence of out and True at it
  fold          acc = INIT; for x in a: acc = U(acc, x); return acc
  scan          the same, returning the list of intermediate acc values
  run_max       longest run of consecutive elements with P(x)
  recursive     structural recursion over nested lists / dicts

Candidates are returned in solve.py's format with source "sketch-<family>".
All hole terms are built from synth's trusted operator table and evaluated
in-process, the same way the expression search evaluates its terms; the
rendered programs are checked in the sandbox later (pool labels, verify).
"""
import itertools
import math
import random
import signal
import time

import solve
import synth

IMPORTS = solve.IMPORTS
ENV = {"math": math, "collections": __import__("collections"), "statistics": __import__("statistics"),
       "itertools": itertools, "re": __import__("re"), "heapq": __import__("heapq")}


class _Slow(Exception):
    pass


def _on_alarm(*a):
    raise _Slow


class _limit:
    """CPU-time limit for evaluating one hole filling (terms like x ** acc can explode)."""

    def __init__(self, secs):
        self.secs = secs

    def __enter__(self):
        self.prev = signal.getitimer(signal.ITIMER_PROF)[0]
        self.t0 = time.process_time()
        self.old = signal.signal(signal.SIGPROF, _on_alarm)
        signal.setitimer(signal.ITIMER_PROF, min(self.secs, self.prev) if self.prev > 0 else self.secs)

    def __exit__(self, *a):
        signal.setitimer(signal.ITIMER_PROF, 0)
        signal.signal(signal.SIGPROF, self.old)
        if self.prev > 0:
            left = self.prev - (time.process_time() - self.t0)
            if left <= 0.001:
                raise _Slow  # the enclosing limit has run out
            signal.setitimer(signal.ITIMER_PROF, left)
        return False


def _header(task):
    if task.bench == "humaneval":
        return task.prompt.rstrip() + "\n"
    return f"def {task.name}({', '.join(task.params)}):\n"


def _cand(task, fam, expr, cost, body):
    code = _header(task) + f"    {IMPORTS}\n" + body
    return {"source": f"sketch-{fam}", "expr": expr, "cost": cost, "code": code}


def _is_int(v):
    return type(v) is int


def _pred_search(contexts, target, variables, consts, costs, budget, max_cost=7, n=4, probes=()):
    """Predicates fitting `target` on `contexts`. Probe contexts (no target) keep programs that
    agree on the examples but differ elsewhere apart, so more than one solution survives."""
    s = synth.Search(list(contexts) + list(probes), variables, consts, costs, target=tuple(target), cmp="eq",
                     max_cost=max_cost, deadline=time.process_time() + budget, max_terms=60000,
                     n_real=len(contexts))
    s.run(stop_on_solution=True, extra_after=2)
    sols = sorted(s.solutions, key=lambda t: t.cost)
    out, seen = [], set()
    for t in sols:
        if t.expr in seen:
            continue
        seen.add(t.expr)
        out.append(t)
        if len(out) >= n:
            break
    return out


# ------------------------------------------------------------------ next / prev search

def next_search(task, consts, costs, budget):
    exs = task.examples
    out = []
    for pi, p in enumerate(task.params):
        if not all(_is_int(e.args[pi]) and _is_int(e.out) for e in exs):
            continue
        for direction in (1, -1):
            for start in (1, 0):
                ctx_pos, ctx_neg = [], []
                ok = True
                for e in exs:
                    n, y = e.args[pi], e.out
                    base = dict(zip(task.params, e.args))
                    if direction == 1:
                        lo = n + start
                        if y < lo or y - lo > 400:
                            ok = False
                            break
                        negs = range(lo, y)
                    else:
                        hi = n - start
                        if y > hi or hi - y > 400:
                            ok = False
                            break
                        negs = range(y + 1, hi + 1)
                    base.pop(p)
                    ctx_pos.append(dict(base, num=y))
                    ctx_neg += [dict(base, num=v) for v in negs]
                if not ok or not ctx_neg:
                    continue
                if len(ctx_neg) > 150:
                    ctx_neg = random.Random(0).sample(ctx_neg, 150)
                ctxs = ctx_pos + ctx_neg
                tgt = [True] * len(ctx_pos) + [False] * len(ctx_neg)
                variables = [("num", 1)] + [(q, 2) for q in task.params if q != p]
                rng = random.Random(5)
                lo_v = min(c["num"] for c in ctxs)
                hi_v = max(c["num"] for c in ctxs)
                probes = [dict(ctxs[0], num=rng.randint(max(0, lo_v // 2), hi_v * 2 + 10)) for _ in range(12)]
                for t in _pred_search(ctxs, tgt, variables, consts, costs, budget / 4, n=8, probes=probes):
                    if "num" not in t.uses:
                        continue
                    init = f"{p} + 1" if (direction, start) == (1, 1) else (
                        f"{p} - 1" if (direction, start) == (-1, 1) else p)
                    step = "num += 1" if direction == 1 else "num -= 1"
                    body = (f"    num = {init}\n    while not {t.expr}:\n        {step}\n"
                            f"        if abs(num - {p}) > 10 ** 5:\n            return None\n    return num\n")
                    fam = "next" if direction == 1 else "prev"
                    out.append(_cand(task, fam, f"{fam}[{init}]:{t.expr}", t.cost + 3, body))
    return out


# ------------------------------------------------------------------ first match

def first_match(task, consts, costs, budget):
    exs = task.examples
    out = []
    for pi, p in enumerate(task.params):
        if not all(type(e.args[pi]) in (list, tuple, str) for e in exs):
            continue
        for mode in ("value", "index"):
            ctxs, tgt = [], []
            default = None
            ok = True
            for e in exs:
                a = list(e.args[pi])
                base = dict(zip(task.params, e.args))
                y = e.out
                if mode == "value":
                    pos = next((j for j, x in enumerate(a) if x == y and type(x) == type(y)), None)
                else:
                    pos = y if _is_int(y) and 0 <= y < len(a) else None
                if pos is None:
                    if default is not None and default != y:
                        ok = False
                        break
                    default = y
                    if mode == "index" and y not in (-1, len(a)):
                        ok = False
                        break
                    pos = len(a)
                for j in range(min(pos + 1, len(a))):
                    ctxs.append(dict(base, el=a[j], pos=j))
                    tgt.append(j == pos)
            if not ok or not ctxs:
                continue
            if len(ctxs) > 300:
                continue
            variables = [("el", 1), ("pos", 3)] + [(q, 2) for q in task.params]
            rng = random.Random(6)
            probes = []
            for _ in range(10):
                c = dict(rng.choice(ctxs))
                other = rng.choice(ctxs)
                c["el"], c["pos"] = other["el"], rng.randint(0, 8)
                probes.append(c)
            for t in _pred_search(ctxs, tgt, variables, consts, costs, budget / 4, max_cost=6, n=6, probes=probes):
                if "el" not in t.uses and "pos" not in t.uses:
                    continue
                ret = "el" if mode == "value" else "pos"
                defaults = [default] if default is not None else ([None, -1] if mode == "value" else [-1, None])
                if default is not None and mode == "index" and default == len(exs[0].args[pi]):
                    defaults = [f"len({p})"]
                for d in defaults[:2]:
                    dv = d if isinstance(d, str) and d.startswith("len(") else repr(d)
                    body = (f"    for pos, el in enumerate({p}):\n        if {t.expr}:\n            return {ret}\n"
                            f"    return {dv}\n")
                    out.append(_cand(task, "first", f"first[{mode}]:{t.expr}|{dv}", t.cost + 3, body))
    return out


# ------------------------------------------------------------------ fold / scan

INITS = [("0", 0, 1), ("1", 1, 1), ("''", "", 2), ("[]", [], 3)]


def _update_bank(elem_vals, consts, costs, budget, max_cost=5):
    """Distinct update functions U(acc, x) over sample (acc, x) values."""
    rng = random.Random(3)
    samples = []
    nums = [v for v in elem_vals if type(v) in (int, float)]
    strs = [v for v in elem_vals if type(v) is str]
    if nums:
        for _ in range(10):
            samples.append({"acc": rng.choice([0, 1, 2, 5, 7, -3, 12]), "x": rng.choice(nums)})
    elif strs:
        for _ in range(10):
            samples.append({"acc": rng.choice(["", "a", "ab", "xyz"]), "x": rng.choice(strs)})
    else:
        return []
    s = synth.Search(samples, [("acc", 1), ("x", 1)], consts, costs, target=None, max_cost=max_cost,
                     deadline=time.process_time() + budget, max_terms=20000)
    s.run(stop_on_solution=False)
    terms = [t for t in s.all_terms() if {"acc", "x"} <= t.uses and t.typ in ("int", "float", "str", "bool")]
    terms.sort(key=lambda t: t.cost)
    return terms[:2500]


def _fold_run(fn, init, seq, scan=False, first_as_init=False):
    acc = init
    items = list(seq)
    hist = []
    if first_as_init:
        if not items:
            raise ValueError
        acc, items = items[0], items[1:]
        hist.append(acc)
    for x in items:
        acc = fn(acc, x)
        if type(acc) is int and abs(acc) > 10 ** 30:
            raise ValueError
        if type(acc) is str and len(acc) > 5000:
            raise ValueError
        if scan:
            hist.append(acc)
    return hist if scan else acc


def fold(task, consts, costs, budget):
    exs = task.examples
    out = []
    if any(type(e.out) is bool for e in exs):
        return out  # yes/no answers: folds fit by coincidence; any/all cover the real cases
    t_end = time.process_time() + budget
    for pi, p in enumerate(task.params):
        if not all(type(e.args[pi]) in (list, tuple, str) and len(e.args[pi]) >= 2 for e in exs):
            continue
        elems = [x for e in exs for x in e.args[pi]]
        terms = _update_bank(elems, consts, costs, budget * 0.3)
        if not terms:
            continue
        others = [q for q in task.params if q != p]
        for t in terms:
            if time.process_time() > t_end:
                break
            if any(o in t.expr for o in others):
                continue
            try:
                fn = eval(f"lambda acc, x: {t.expr}", dict(ENV))
            except Exception:
                continue
            for scan in (False, True):
                for init_src, init, icost in INITS + [("first", None, 1)]:
                    good = True
                    for e in exs:
                        try:
                            with _limit(0.02):
                                r = _fold_run(fn, init, e.args[pi], scan, init_src == "first")
                        except (Exception, _Slow):
                            good = False
                            break
                        if scan and type(e.out) is tuple:
                            r = tuple(r)
                        if not (r == e.out and type(r) == type(e.out)) and not (
                                e.cmp == "close" and type(r) in (int, float) and abs(r - e.out) < 1e-6 * max(1, abs(e.out))):
                            good = False
                            break
                    if not good:
                        continue
                    wrap = "tuple(out)" if scan and type(exs[0].out) is tuple else "out"
                    if init_src == "first":
                        head = f"    acc = {p}[0]\n    out = [acc]\n    for x in {p}[1:]:\n"
                    else:
                        head = f"    acc = {init_src}\n    out = []\n    for x in {p}:\n"
                    body = head + f"        acc = {t.expr}\n"
                    if scan:
                        body += f"        out.append(acc)\n    return {wrap}\n"
                    else:
                        body += "    return acc\n"
                    fam = "scan" if scan else "fold"
                    out.append(_cand(task, fam, f"{fam}[{init_src}]:{t.expr}", t.cost + icost + 2, body))
                    if len(out) > 30:
                        return out
    return out


# ------------------------------------------------------------------ runs

def run_max(task, consts, costs, budget):
    exs = task.examples
    out = []
    if not all(_is_int(e.out) for e in exs):
        return out
    for pi, p in enumerate(task.params):
        if not all(type(e.args[pi]) in (list, tuple, str) for e in exs):
            continue
        elems = [x for e in exs for x in e.args[pi]]
        if not elems:
            continue
        ctx = [{"x": v} for v in elems[:200]]
        s = synth.Search(ctx, [("x", 1)], consts, costs, target=None, max_cost=4,
                         deadline=time.process_time() + budget * 0.5, max_terms=8000)
        s.run(stop_on_solution=False)
        preds = [t for t in s.all_terms() if t.typ == "bool" and "x" in t.uses][:400]
        for t in preds:
            fn = eval(f"lambda x: {t.expr}", dict(ENV))
            good = True
            for e in exs:
                best = cur = 0
                try:
                    with _limit(0.02):
                        for x in e.args[pi]:
                            cur = cur + 1 if fn(x) else 0
                            best = max(best, cur)
                except (Exception, _Slow):
                    good = False
                    break
                if best != e.out:
                    good = False
                    break
            if good:
                body = (f"    best = cur = 0\n    for x in {p}:\n        if {t.expr}:\n            cur += 1\n"
                        f"            best = max(best, cur)\n        else:\n            cur = 0\n    return best\n")
                out.append(_cand(task, "run", f"run:{t.expr}", t.cost + 3, body))
        # runs of equal / increasing neighbours
        for rel, src in (("eq", "x == prev"), ("inc", "x > prev"), ("dec", "x < prev")):
            good = True
            for e in exs:
                a = list(e.args[pi])
                best = cur = 1 if a else 0
                try:
                    for prev, x in zip(a, a[1:]):
                        cond = x == prev if rel == "eq" else (x > prev if rel == "inc" else x < prev)
                        cur = cur + 1 if cond else 1
                        best = max(best, cur)
                except Exception:
                    good = False
                    break
                if best != e.out:
                    good = False
                    break
            if good:
                body = (f"    if not {p}:\n        return 0\n    best = cur = 1\n"
                        f"    for prev, x in zip({p}, {p}[1:]):\n        cur = cur + 1 if {src} else 1\n"
                        f"        best = max(best, cur)\n    return best\n")
                out.append(_cand(task, "run", f"run:{rel}", 5, body))
    return out


# ------------------------------------------------------------------ structural recursion

REC_TYPES = [("dict", "dict"), ("list", "list"), ("(list, tuple)", "seq")]
REC_CHILDREN = {"dict": ["{v}.values()"], "list": ["{v}"], "seq": ["{v}"]}
REC_COMB = [
    ("1 + max(r, default=0)", 2), ("max(r, default=0) + 1 if r else 1", 3), ("sum(r)", 1), ("1 + sum(r)", 2),
    ("[y for s in r for y in s]", 2), ("max(r, default=0)", 2), ("sum(r) + 1", 2),
]
REC_BASE = [("0", 1), ("1", 1), ("{v}", 1), ("[{v}]", 2), ("({v},)", 2)]


def recursive(task, consts, costs, budget):
    exs = task.examples
    out = []
    if len(task.params) != 1:
        return out
    v = task.params[0]
    nested = any(isinstance(e.args[0], (list, tuple, dict)) and any(
        isinstance(c, (list, tuple, dict)) for c in (e.args[0].values() if isinstance(e.args[0], dict) else e.args[0]))
        for e in exs)
    if not nested:
        return out
    for tsrc, tk in REC_TYPES:
        for ch in REC_CHILDREN[tk]:
            for comb, cc in REC_COMB:
                for base, bc in REC_BASE:
                    chs = ch.format(v=v)
                    bs = base.format(v=v)
                    src = (f"def _rec({v}):\n    if isinstance({v}, {tsrc}):\n"
                           f"        r = [_rec(c) for c in {chs.replace(v, v)}]\n        return {comb}\n    return {bs}\n")
                    ns = dict(ENV)
                    try:
                        exec(src, ns)
                        fn = ns["_rec"]
                        with _limit(0.05):
                            good = all(_eq(fn(e.args[0]), e.out, e.cmp) for e in exs)
                    except (Exception, _Slow):
                        good = False
                    if good:
                        body = ("    " + src.replace("\n", "\n    ").rstrip() + "\n" + f"    return _rec({v})\n")
                        out.append(_cand(task, "rec", f"rec[{tsrc}|{comb}|{bs}]", cc + bc + 3, body))
    return out


def _eq(a, b, cmp):
    if cmp == "set":
        try:
            return set(a) == set(b)
        except TypeError:
            return False
    if cmp == "close":
        try:
            return abs(a - b) <= 1e-6 * max(1, abs(b))
        except TypeError:
            return False
    return a == b and type(a) == type(b)


_TDV = None


def _td_values():
    global _TDV
    if _TDV is None:
        import os
        import json
        p = os.environ.get("PLC_TD", "")
        _TDV = json.load(open(p)).get("families", {}) if p and os.path.exists(p) else {}
    return _TDV


FAMILIES = [("next", next_search), ("first", first_match), ("run", run_max), ("rec", recursive), ("fold", fold)]


def candidates(task, budget=4.0, prior=None):
    if not task.examples:
        return []
    costs, pconsts = {}, {}
    if prior is not None:
        costs, pconsts, _, _ = prior.costs_for(task)
    consts = solve.constants_for(task, pconsts)
    out = []
    t0 = time.process_time()
    share = budget / len(FAMILIES)
    fams = list(FAMILIES)
    tdv = _td_values()
    if tdv:
        # TD-learned family values (td.py): most valuable families first, with more budget
        val = {n: max(tdv.get(n, 0.0), tdv.get("prev", 0.0) if n == "next" else 0.0,
                      tdv.get("scan", 0.0) if n == "fold" else 0.0) for n, _ in fams}
        fams.sort(key=lambda nf: -val[nf[0]])
        tot = sum(0.1 + v for v in val.values())
    for name, fn in fams:
        if tdv:
            share = budget * (0.1 + val[name]) / tot
        left = budget - (time.process_time() - t0)
        if left <= 0.05:
            break
        try:
            with _limit(min(left, share * 1.5) * 2 + 0.5):
                out += fn(task, consts, costs, min(left, share * 1.5))
        except MemoryError:
            import memwatch
            memwatch.hit("sketch")
        except (synth.Budget, RecursionError, _Slow):
            pass
    return out


if __name__ == "__main__":
    import sys
    import tasks
    import prior as _prior
    pr = _prior.Prior.load()
    ids = sys.argv[2].split(",")
    ts = {t.task_id: t for t in tasks.load(sys.argv[1])}
    for i in ids:
        t = ts[i]
        t0 = time.process_time()
        cs = candidates(t, 4.0, pr)
        print(t.task_id, t.description[:80], round(time.process_time() - t0, 2))
        for c in cs[:8]:
            print("   ", c["source"], c["expr"][:100])
