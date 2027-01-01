"""Operations mined from the Python standard library (round 2), for ints, strings and lists.

Candidates come from introspection: every zero-argument `str` method, unary builtins, `math` / `statistics`
functions, `operator` binaries with a small constant (1-5, 10), `itertools.accumulate` variants, and filters by
predicates. Each int -> int op is also lifted to lists (map), each predicate to a list filter. Candidates are
run on a probe set; ones that fail everywhere are dropped, and ones that behave identically on every probe are
merged (observational equivalence), so the pool holds one operation per distinct behaviour.
"""
import math, statistics, operator, itertools, inspect, functools
from .compose import freeze, kind

PROBE_INT = [0, 1, 2, 3, 5, 7, 10, 12, 25, 36, 99, 128, -4]
PROBE_STR = ["cat", "House", "level", "a b c", "hello world", "x", "Banana", "racecar", "AbC", "mississippi"]
PROBE_LIST = [(3, 1, 2), (5, 5, 1, 0), (1, 2, 3, 4, 5, 6), (7,), (2, 4, 4, 8, 1), (9, 0, 9, 3), (1, 1, 2, 3, 5, 8), (10, 20, 30)]

CONSTS = (1, 2, 3, 4, 5, 10)


def _safe(fn, out_kind=None):
    def f(x):
        try:
            with_timeout = fn(x)
        except Exception:
            return None
        if isinstance(with_timeout, (map, filter, reversed, itertools.accumulate)) or inspect.isgenerator(with_timeout):
            with_timeout = tuple(with_timeout)
        if isinstance(with_timeout, (list, set, frozenset)):
            with_timeout = tuple(sorted(with_timeout)) if isinstance(with_timeout, (set, frozenset)) else tuple(with_timeout)
        if isinstance(with_timeout, bool):
            with_timeout = int(with_timeout)
        if isinstance(with_timeout, float):
            if not math.isfinite(with_timeout):
                return None
            if with_timeout.is_integer():
                with_timeout = int(with_timeout)
        if isinstance(with_timeout, int) and abs(with_timeout) > 10 ** 12:
            return None
        if isinstance(with_timeout, str) and len(with_timeout) > 200:
            return None
        if isinstance(with_timeout, tuple) and (len(with_timeout) > 200 or not all(isinstance(v, (int, str, float)) for v in with_timeout)):
            return None
        return with_timeout
    return f


def _int_candidates():
    C = {}
    for name in ("factorial", "isqrt", "floor", "ceil"):
        fn = getattr(math, name)
        C[f"math.{name}"] = (lambda fn: lambda x: fn(x) if (fn is not math.factorial or 0 <= x <= 12) else None)(fn)
    C["math.comb2"] = lambda x: math.comb(x, 2) if x >= 0 else None
    for k in CONSTS:
        for opn in ("add", "sub", "mul", "floordiv", "mod", "pow"):
            if opn == "pow" and k > 3:
                continue
            C[f"operator.{opn}({k})"] = (lambda f, k: lambda x: f(x, k))(getattr(operator, opn), k)
        C[f"math.gcd({k})"] = (lambda k: lambda x: math.gcd(x, k))(k)
    for n in ("abs", "bin", "hex", "oct", "str"):
        C[f"builtins.{n}"] = getattr(__builtins__, n) if isinstance(__builtins__, dict) is False else __builtins__[n]
    C["str.len"] = lambda x: len(str(abs(x)))
    C["digits"] = lambda x: tuple(int(c) for c in str(abs(x)))
    C["bit_count"] = lambda x: bin(x).count("1") if x >= 0 else None
    return C


def _str_candidates():
    C = {}
    for n, m in inspect.getmembers(str):
        if n.startswith("_") or n in ("maketrans", "format", "format_map", "encode", "expandtabs", "splitlines"):
            continue
        try:
            sig = inspect.signature(m)
            ok = len([p for p in sig.parameters.values() if p.default is p.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]) == 1
        except (ValueError, TypeError):
            ok = n in ("upper", "lower", "title", "swapcase", "capitalize", "casefold", "strip", "split", "isalpha", "isupper", "islower", "isdigit")
        if ok:
            C[f"str.{n}"] = (lambda m: lambda s: m(s))(m)
    for n in ("len", "sorted", "reversed", "set", "list"):
        C[f"builtins.{n}"] = {"len": len, "sorted": sorted, "reversed": lambda s: "".join(reversed(s)), "set": lambda s: "".join(sorted(set(s))),
                             "list": list}[n]
    C["vowel_count"] = lambda s: sum(c in "aeiouAEIOU" for c in s)
    C["ord_first"] = lambda s: ord(s[0]) if s else None
    return C


def _list_candidates(int_ops):
    C = {}
    agg = {"len": len, "sum": sum, "min": min, "max": max, "prod": math.prod, "mean": statistics.mean, "median": statistics.median,
           "mode": statistics.mode, "sorted": sorted, "reversed": lambda l: tuple(reversed(l)), "set": lambda l: tuple(sorted(set(l))),
           "any": any, "all": all, "argmax": lambda l: max(range(len(l)), key=lambda i: l[i]), "argmin": lambda l: min(range(len(l)), key=lambda i: l[i]),
           "nunique": lambda l: len(set(l)), "range_": lambda l: max(l) - min(l)}
    for n, f in agg.items():
        C[f"list.{n}"] = f
    C["itertools.accumulate(add)"] = lambda l: tuple(itertools.accumulate(l))
    C["itertools.accumulate(mul)"] = lambda l: tuple(itertools.accumulate(l, operator.mul))
    C["itertools.accumulate(max)"] = lambda l: tuple(itertools.accumulate(l, max))
    C["itertools.accumulate(min)"] = lambda l: tuple(itertools.accumulate(l, min))
    for opn in ("add", "sub", "mul"):
        C[f"pairwise.{opn}"] = (lambda f: lambda l: tuple(f(l[i + 1], l[i]) for i in range(len(l) - 1)))(getattr(operator, opn))
    for k in (1, 2, 3):
        C[f"slice[:{k}]"] = (lambda k: lambda l: tuple(l[:k]))(k)
        C[f"slice[{k}:]"] = (lambda k: lambda l: tuple(l[k:]))(k)
        C[f"slice[-{k}:]"] = (lambda k: lambda l: tuple(l[-k:]))(k)
        C[f"rotate{k}"] = (lambda k: lambda l: tuple(l[k:] + l[:k]))(k)
    C["slice[::2]"] = lambda l: tuple(l[::2]); C["slice[1::2]"] = lambda l: tuple(l[1::2])
    preds = {"even": lambda v: v % 2 == 0, "odd": lambda v: v % 2 == 1, "pos": lambda v: v > 0, "nonzero": lambda v: v != 0,
             "prime": lambda v: v > 1 and all(v % p for p in range(2, int(v ** 0.5) + 1))}
    for k in (2, 3, 4, 5):
        preds[f"gt{k}"] = (lambda k: lambda v: v > k)(k)
        preds[f"lt{k}"] = (lambda k: lambda v: v < k)(k)
    for pn, p in preds.items():
        C[f"filter({pn})"] = (lambda p: lambda l: tuple(v for v in l if p(v)))(p)
        C[f"count({pn})"] = (lambda p: lambda l: sum(1 for v in l if p(v)))(p)
    for n, f in int_ops.items():
        C[f"map({n})"] = (lambda f: lambda l: tuple(f(v) for v in l))(f)
    C["sorted(key=abs)"] = lambda l: tuple(sorted(l, key=abs))
    C["sorted(desc)"] = lambda l: tuple(sorted(l, reverse=True))
    C["dedupe"] = lambda l: tuple(dict.fromkeys(l))
    C["counts_sorted"] = lambda l: tuple(sorted(Counter_(l).values(), reverse=True))
    return C


def Counter_(l):
    from collections import Counter
    return Counter(l)


def _dedupe(cands, probes, k):
    out, seen = {}, {}
    for n, f in cands.items():
        g = _safe(f)
        vals = tuple(freeze(g(p)) for p in probes)
        if all(v is None for v in vals):
            continue
        if vals in seen:
            continue
        seen[vals] = n
        out[n] = (k, g, 0.03)
    return out


@functools.lru_cache(None)
def mined_ops():
    """name -> (input kind, fn, cost) in icl.compose's op format; one op per distinct behaviour."""
    ints = _int_candidates()
    ops = {}
    ops.update({"std:" + n: v for n, v in _dedupe(ints, PROBE_INT, "int").items()})
    ops.update({"std:" + n: v for n, v in _dedupe(_str_candidates(), PROBE_STR, "str").items()})
    int_simple = {n: f for n, f in ints.items() if n.startswith(("operator.", "math.")) or n in ("builtins.abs",)}
    ops.update({"std:" + n: v for n, v in _dedupe(_list_candidates(int_simple), PROBE_LIST, "list").items()})
    return ops
