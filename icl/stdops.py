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
        if "random" in n.lower() or "spy" in n.lower():
            continue  # post-freeze-4 fix: nondeterministic or stateful library functions are not operations
        g = _safe(f)
        vals = tuple(freeze(g(p)) for p in probes)
        if all(v is None for v in vals):
            continue
        if tuple(freeze(g(p)) for p in probes) != vals:
            continue  # not deterministic
        if vals in seen:
            continue
        seen[vals] = n
        out[n] = (k, g, 0.03)
    return out


def _list_more():
    """Round 3: collections / itertools / enumerate-derived list ops, and filters relative to the list itself."""
    from collections import Counter
    C = {}
    C["itertools.groupby:rle_flat"] = lambda l: tuple(v for k, g in itertools.groupby(l) for v in (k, len(list(g))))
    C["itertools.groupby:rle_pairs"] = lambda l: tuple((k, len(list(g))) for k, g in itertools.groupby(l))
    C["itertools.groupby:keys"] = lambda l: tuple(k for k, _ in itertools.groupby(l))
    C["itertools.groupby:lengths"] = lambda l: tuple(len(list(g)) for _, g in itertools.groupby(l))
    C["collections.Counter:map_count"] = lambda l: (lambda c: tuple(c[v] for v in l))(Counter(l))
    C["collections.Counter:most_common"] = lambda l: Counter(l).most_common(1)[0][0] if l else None
    C["collections.Counter:least_common"] = lambda l: Counter(l).most_common()[-1][0] if l else None
    C["collections.Counter:unique_once"] = lambda l: (lambda c: tuple(v for v in l if c[v] == 1))(Counter(l))
    C["collections.Counter:repeated"] = lambda l: (lambda c: tuple(dict.fromkeys(v for v in l if c[v] > 1)))(Counter(l))
    C["collections.Counter:by_freq"] = lambda l: tuple(v for v, _ in sorted(Counter(l).items(), key=lambda t: (-t[1], t[0])))
    for n, f in (("add", operator.add), ("sub", operator.sub), ("rsub", lambda x, i: i - x), ("mul", operator.mul)):
        C[f"enumerate:{n}_index"] = (lambda f: lambda l: tuple(f(v, i) for i, v in enumerate(l)))(f)
        C[f"enumerate:{n}_index1"] = (lambda f: lambda l: tuple(f(v, i + 1) for i, v in enumerate(l)))(f)
    refs = {"first": lambda l: l[0], "last": lambda l: l[-1], "mean": lambda l: sum(l) / len(l), "max": max, "min": min}
    for rn, r in refs.items():
        for cn, cmp in (("gt", operator.gt), ("lt", operator.lt), ("ne", operator.ne), ("ge", operator.ge)):
            C[f"filter({cn} {rn})"] = (lambda r, cmp, rn: lambda l: tuple(v for i, v in enumerate(l) if cmp(v, r(l)) and not (rn == "first" and i == 0)))(r, cmp, rn)
    C["sorted(by count)"] = lambda l: (lambda c: tuple(sorted(l, key=lambda v: (c[v], v))))(Counter(l))
    C["cumsum_reverse"] = lambda l: tuple(itertools.accumulate(l[::-1]))[::-1]
    C["zip_halves_add"] = lambda l: tuple(a + b for a, b in zip(l[:len(l) // 2], l[len(l) // 2:])) if len(l) % 2 == 0 else None
    C["interleave_halves"] = lambda l: tuple(v for p in zip(l[:len(l) // 2], l[len(l) // 2:]) for v in p) if len(l) % 2 == 0 else None
    return C


def _int_grammar():
    """Round 3: int ops generated from a small grammar instead of written one by one:
    u(x) o v(x) for unary u, v and o in {+, -, *}, and parity branches e(x) if x even else o(x)."""
    def rev(x):
        return int(str(abs(x))[::-1]) * (1 if x >= 0 else -1)
    def ds(x):
        return sum(int(c) for c in str(abs(x)))
    def sdesc(x):
        return int("".join(sorted(str(abs(x)), reverse=True)))
    def sasc(x):
        return int("".join(sorted(str(abs(x)))))
    U = {"id": lambda x: x, "rev": rev, "ds": ds, "sq": lambda x: x * x, "nd": lambda x: len(str(abs(x))), "sdesc": sdesc, "sasc": sasc,
         "prod_digits": lambda x: math.prod(int(c) for c in str(abs(x)))}
    C = {"digits_sorted_desc": sdesc, "digits_sorted_asc": sasc, "prod_digits": U["prod_digits"]}
    names = list(U)
    for i, a in enumerate(names):
        for b in names[i:]:
            for on, o in (("+", operator.add), ("*", operator.mul), ("-", operator.sub)):
                if a == "id" and b == "id":
                    continue
                C[f"{a}(x){on}{b}(x)"] = (lambda fa, fb, o: lambda x: o(fa(x), fb(x)))(U[a], U[b], o)
                if on == "-":
                    C[f"{b}(x){on}{a}(x)"] = (lambda fa, fb, o: lambda x: o(fb(x), fa(x)))(U[a], U[b], o)
    B = {"half": lambda x: x // 2, "3x+1": lambda x: 3 * x + 1, "x+1": lambda x: x + 1, "x-1": lambda x: x - 1, "2x": lambda x: 2 * x,
         "x": lambda x: x, "-x": lambda x: -x, "x+2": lambda x: x + 2, "sq": lambda x: x * x, "0": lambda x: 0}
    for e, fe in B.items():
        for o, fo in B.items():
            if e != o:
                C[f"even?{e}:{o}"] = (lambda fe, fo: lambda x: fe(x) if x % 2 == 0 else fo(x))(fe, fo)
    return C


@functools.lru_cache(None)
def mined_ops():
    """name -> (input kind, fn, cost) in icl.compose's op format; one op per distinct behaviour."""
    ints = _int_candidates()
    ops = {}
    ops.update({"std:" + n: v for n, v in _dedupe(ints, PROBE_INT, "int").items()})
    ops.update({"std:" + n: v for n, v in _dedupe(_str_candidates(), PROBE_STR, "str").items()})
    int_simple = {n: f for n, f in ints.items() if n.startswith(("operator.", "math.")) or n in ("builtins.abs",)}
    ops.update({"std:" + n: v for n, v in _dedupe(_list_candidates(int_simple), PROBE_LIST, "list").items()})
    # round 3 additions, deduplicated against everything above
    seen_int = {tuple(freeze(v[1](p)) for p in PROBE_INT) for k, v in ops.items() if v[0] == "int"}
    for n, v in _dedupe(_int_grammar(), PROBE_INT, "int").items():
        sig = tuple(freeze(v[1](p)) for p in PROBE_INT)
        if sig not in seen_int:
            seen_int.add(sig)
            ops["gram:" + n] = (v[0], v[1], 0.035)
    seen_list = {tuple(freeze(v[1](p)) for p in PROBE_LIST) for k, v in ops.items() if v[0] == "list"}
    for n, v in _dedupe(_list_more(), PROBE_LIST, "list").items():
        sig = tuple(freeze(v[1](p)) for p in PROBE_LIST)
        if sig not in seen_list:
            seen_list.add(sig)
            ops["std:" + n] = v
    return ops


# ---------------------------------------------------------------- round 4: more generic sources
def _str_more():
    """Regex and string-method transforms (the `re` module over a small pattern grammar), rotations, case."""
    import re
    C = {}
    pats = {"(.)\\1+": "\\1", "(.)(.)": "\\2\\1", "([aeiou])": "\\1\\1", "(\\w)": "\\1\\1", "[aeiou]": "", "[^aeiou]": "",
            "^(.)(.*)(.)$": "\\3\\2\\1", "^(.)": "", "(.)$": "", "([aeiou])": "*", "([^aeiou])": "\\1\\1"}
    for p, r in pats.items():
        C[f"re.sub({p!r},{r!r})"] = (lambda p, r: lambda s: re.sub(p, r, s))(p, r)
    for k in (1, 2, 3):
        C[f"rotl{k}"] = (lambda k: lambda s: s[k:] + s[:k] if len(s) > k else None)(k)
        C[f"rotr{k}"] = (lambda k: lambda s: s[-k:] + s[:-k] if len(s) > k else None)(k)
    C["mirror"] = lambda s: s + s[::-1]
    C["palin"] = lambda s: s + s[-2::-1]
    C["alt_case"] = lambda s: "".join(c.upper() if i % 2 == 0 else c.lower() for i, c in enumerate(s))
    C["cap_last"] = lambda s: s[:-1] + s[-1:].upper()
    C["middle"] = lambda s: s[len(s) // 2] if s else None
    C["sort_desc"] = lambda s: "".join(sorted(s, reverse=True))
    C["evens"] = lambda s: s[::2]
    C["odds"] = lambda s: s[1::2]
    C["halves_swap"] = lambda s: s[len(s) // 2:] + s[:len(s) // 2]
    C["interleave_halves"] = lambda s: "".join(a + b for a, b in zip(s[:(len(s) + 1) // 2], s[(len(s) + 1) // 2:])) + (s[len(s) // 2] if len(s) % 2 else "")
    C["letter_positions"] = lambda s: "".join(str(ord(c) - 96) for c in s.lower() if c.isalpha())
    C["first_last"] = lambda s: s[0] + s[-1] if s else None
    C["count_vowels"] = lambda s: sum(c in "aeiou" for c in s.lower())
    C["count_consonants"] = lambda s: sum(c.isalpha() and c not in "aeiou" for c in s.lower())
    C["ends_vowel"] = lambda s: int(s[-1:].lower() in "aeiou")
    return C


def _int_more():
    """Binary and base formatting, digit rotations and divisor arithmetic."""
    def digits(x):
        return str(abs(x))
    C = {
        "bin_as_int": lambda x: int(bin(x)[2:]) if x >= 0 else None, "bin_str": lambda x: bin(x)[2:] if x >= 0 else None,
        "from_binary_digits": lambda x: int(str(x), 2) if set(str(x)) <= {"0", "1"} else None,
        "reverse_bits": lambda x: int(bin(x)[2:][::-1], 2) if x > 0 else None, "bit_length": lambda x: x.bit_length(),
        "trailing_zeros_bin": lambda x: (x & -x).bit_length() - 1 if x > 0 else None,
        "rotl_digits": lambda x: int(digits(x)[1:] + digits(x)[:1]) if x >= 10 else None,
        "rotr_digits": lambda x: int(digits(x)[-1:] + digits(x)[:-1]) if x >= 10 else None,
        "base3": lambda x: int(_base(x, 3)) if x >= 0 else None, "base8": lambda x: int(_base(x, 8)) if x >= 0 else None,
        "is_pow2": lambda x: int(x > 0 and x & (x - 1) == 0), "next_pow2": lambda x: 1 << (x - 1).bit_length() if x > 0 else None,
        "prev_pow2": lambda x: 1 << (x.bit_length() - 1) if x > 0 else None,
        "n_divisors": lambda x: sum(1 for d in range(1, x + 1) if x % d == 0) if 0 < x <= 5000 else None,
        "sum_divisors": lambda x: sum(d for d in range(1, x + 1) if x % d == 0) if 0 < x <= 5000 else None,
        "largest_prime_factor": lambda x: _lpf(x) if 1 < x <= 10 ** 6 else None,
        "n_prime_factors": lambda x: _npf(x) if 1 < x <= 10 ** 6 else None,
        "alt_digit_sum": lambda x: sum(int(c) * (-1) ** i for i, c in enumerate(digits(x))),
        "max_digit": lambda x: max(int(c) for c in digits(x)), "min_digit": lambda x: min(int(c) for c in digits(x)),
        "first_digit": lambda x: int(digits(x)[0]), "drop_last_digit": lambda x: x // 10, "drop_first_digit": lambda x: int(digits(x)[1:] or 0),
        "digital_root": lambda x: 0 if x == 0 else 1 + (abs(x) - 1) % 9, "double_digits": lambda x: int("".join(c + c for c in digits(x))),
        "palindrome_of": lambda x: int(digits(x) + digits(x)[::-1]), "is_palindrome": lambda x: int(digits(x) == digits(x)[::-1]),
        "count_odd_digits": lambda x: sum(int(c) % 2 for c in digits(x)), "fib_of": lambda x: _fib(x) if 0 <= x <= 80 else None,
        "triangular_root": lambda x: (lambda r: r if r * (r + 1) // 2 == x else None)(int(((8 * x + 1) ** 0.5 - 1) / 2)) if x >= 0 else None,
    }
    return C


def _base(x, b):
    if x == 0:
        return "0"
    s = ""
    while x:
        s = str(x % b) + s
        x //= b
    return s


def _lpf(x):
    p, last = 2, 1
    while p * p <= x:
        while x % p == 0:
            last, x = p, x // p
        p += 1
    return x if x > 1 else last


def _npf(x):
    p, n = 2, 0
    while p * p <= x:
        while x % p == 0:
            n, x = n + 1, x // p
        p += 1
    return n + (x > 1)


def _fib(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def _list_mit():
    """more_itertools functions with one iterable (and n in {2, 3}), followed by a per-chunk reducer when they return
    chunks: mined by calling every public function on probe lists."""
    C = {}
    try:
        import more_itertools as mit
    except ImportError:
        return C
    red = {"flat": lambda ch: tuple(v for c in ch for v in c), "sum": lambda ch: tuple(sum(c) for c in ch),
           "max": lambda ch: tuple(max(c) for c in ch), "min": lambda ch: tuple(min(c) for c in ch),
           "rev": lambda ch: tuple(v for c in ch for v in reversed(c)), "len": lambda ch: tuple(len(c) for c in ch),
           "first": lambda ch: tuple(c[0] for c in ch), "last": lambda ch: tuple(c[-1] for c in ch)}
    for name in sorted(dir(mit)):
        if name.startswith("_"):
            continue
        fn = getattr(mit, name)
        if not callable(fn) or isinstance(fn, type):
            continue
        for argspec in ((), (2,), (3,)):
            def call(l, fn=fn, argspec=argspec):
                r = fn(list(l), *argspec)
                if hasattr(r, "__iter__") and not isinstance(r, (str, bytes, dict)):
                    r = [tuple(itertools.islice(x, 50)) if hasattr(x, "__iter__") and not isinstance(x, str) else x
                         for x in itertools.islice(r, 60)]
                return r
            C[f"more_itertools.{name}{argspec}"] = (lambda call: lambda l: (lambda r: tuple(r) if isinstance(r, list) and all(isinstance(v, int) for v in r) else None)(call(l)))(call)
            for rn, rf in red.items():
                C[f"more_itertools.{name}{argspec}|{rn}"] = (lambda call, rf: lambda l: (lambda r: rf(r) if isinstance(r, list) and r and all(isinstance(v, tuple) and v for v in r) else None)(call(l)))(call, rf)
    return C


class _Slow(BaseException):
    pass


def _guarded_dedupe(cands, probes, k, limit_s=0.05):
    """_dedupe with a per-candidate time limit (some library functions are combinatorial or infinite)."""
    import signal
    def alarm(*a):
        raise _Slow
    old = signal.signal(signal.SIGALRM, alarm)
    ok = {}
    try:
        for n, f in cands.items():
            signal.setitimer(signal.ITIMER_REAL, limit_s * len(probes))
            try:
                g = _safe(f)
                for p in probes:
                    g(p)
                ok[n] = f
            except _Slow:
                pass
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
    finally:
        signal.signal(signal.SIGALRM, old)
    return _dedupe(ok, probes, k)


@functools.lru_cache(None)
def mined_ops_r4():
    """Round 4 pool: everything in mined_ops() plus regex/string transforms, int/binary formatting and
    more_itertools, each kept once per distinct behaviour (and only if distinct from the earlier pool)."""
    ops = dict(mined_ops())
    for kind_, cands, probes, prefix in (("str", _str_more(), PROBE_STR, "re:"), ("int", _int_more(), PROBE_INT, "intfmt:"),
                                          ("list", _list_mit(), PROBE_LIST, "mit:")):
        seen = {tuple(freeze(v[1](p)) for p in probes) for k, v in ops.items() if v[0] == kind_}
        for n, v in _guarded_dedupe(cands, probes, kind_).items():
            sig = tuple(freeze(v[1](p)) for p in probes)
            if sig in seen:
                continue
            seen.add(sig)
            ops[prefix + n] = v
    return ops


# ---------------------------------------------------------------- round 7: list grammar (general mechanisms)
def _list_grammar():
    """List operations generated from small grammars rather than written per task:
    (a) element-wise f(x_i, s) for a list statistic or neighbour s and an arithmetic f;
    (b) permutations defined by a key (argsort, ranks, stable partitions, rotations, zigzag, swaps);
    (c) structure (separators, repetition, palindromes, histograms, splits on a value, positions where a
        predicate holds, next greater element, run statistics, k-th distinct values)."""
    from collections import Counter
    C = {}
    stats = {"min": lambda l, i: min(l), "max": lambda l, i: max(l), "len": lambda l, i: len(l), "sum": lambda l, i: sum(l),
             "first": lambda l, i: l[0], "last": lambda l, i: l[-1], "i": lambda l, i: i, "i1": lambda l, i: i + 1,
             "ri": lambda l, i: len(l) - 1 - i, "mirror": lambda l, i: l[len(l) - 1 - i], "prev": lambda l, i: l[i - 1] if i else 0,
             "next": lambda l, i: l[i + 1] if i + 1 < len(l) else 0, "count": lambda l, i: l.count(l[i])}
    fs = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "r-": lambda a, b: b - a, "*": lambda a, b: a * b,
          "max": max, "min": min, "absdiff": lambda a, b: abs(a - b)}
    for sn, sf in stats.items():
        for fn, ff in fs.items():
            C[f"elem:{fn}({sn})"] = (lambda sf, ff: lambda l: tuple(ff(x, sf(list(l), i)) for i, x in enumerate(l)) if l else None)(sf, ff)
    # (b) permutations
    C["perm:argsort"] = lambda l: tuple(sorted(range(len(l)), key=lambda i: (l[i], i)))
    C["perm:argsort_desc"] = lambda l: tuple(sorted(range(len(l)), key=lambda i: (-l[i], i)))
    C["perm:rank_dense"] = lambda l: (lambda u: tuple(u.index(x) for x in l))(sorted(set(l)))
    C["perm:rank_ordinal"] = lambda l: (lambda o: tuple(o.index(i) for i in range(len(l))))(sorted(range(len(l)), key=lambda i: (l[i], i)))
    preds = {"zero": lambda v: v == 0, "nonzero": lambda v: v != 0, "even": lambda v: v % 2 == 0, "odd": lambda v: v % 2 == 1}
    for pn, p in preds.items():
        C[f"perm:{pn}_first"] = (lambda p: lambda l: tuple([x for x in l if p(x)] + [x for x in l if not p(x)]))(p)
        C[f"pos:{pn}"] = (lambda p: lambda l: tuple(i for i, x in enumerate(l) if p(x)))(p)
    C["perm:swap_ends"] = lambda l: tuple([l[-1]] + list(l[1:-1]) + [l[0]]) if len(l) > 1 else None
    C["perm:reverse_middle"] = lambda l: tuple([l[0]] + list(l[1:-1])[::-1] + [l[-1]]) if len(l) > 2 else None
    C["perm:rotate_min_first"] = lambda l: (lambda k: tuple(l[k:] + l[:k]))(list(l).index(min(l))) if l else None
    C["perm:rotate_max_first"] = lambda l: (lambda k: tuple(l[k:] + l[:k]))(list(l).index(max(l))) if l else None
    C["perm:zigzag_minmax"] = lambda l: tuple(_zigzag(sorted(l)))
    C["perm:zigzag_maxmin"] = lambda l: tuple(_zigzag(sorted(l, reverse=True)))
    # (c) structure
    for s in (0, -1):
        C[f"struct:sep{s}"] = (lambda s: lambda l: tuple(v for x in l for v in (x, s))[:-1] if l else None)(s)
    C["struct:repeat_by_value"] = lambda l: tuple(x for x in l for _ in range(max(0, x))) if sum(max(0, x) for x in l) < 200 else None
    for k in (2, 3):
        C[f"struct:repeat_each{k}"] = (lambda k: lambda l: tuple(x for x in l for _ in range(k)))(k)
    C["struct:palindrome_odd"] = lambda l: tuple(list(l) + list(l[-2::-1]))
    C["struct:palindrome_even"] = lambda l: tuple(list(l) + list(l[::-1]))
    C["struct:histogram"] = lambda l: tuple(list(l).count(v) for v in range(max(l) + 1)) if l and 0 <= min(l) and max(l) < 50 else None
    for sep in (0,):
        for rn, rf in (("sum", sum), ("len", len), ("max", max)):
            C[f"struct:split{sep}_{rn}"] = (lambda sep, rf: lambda l: tuple(rf(g) for g in _split(l, sep) if g))(sep, rf)
    C["struct:next_greater"] = lambda l: tuple(next((y for y in l[i + 1:] if y > x), -1) for i, x in enumerate(l))
    C["struct:prev_greater"] = lambda l: tuple(next((y for y in reversed(l[:i]) if y > x), -1) for i, x in enumerate(l))
    C["pos:local_max"] = lambda l: tuple(i for i in range(1, len(l) - 1) if l[i] > l[i - 1] and l[i] > l[i + 1])
    C["pos:local_min"] = lambda l: tuple(i for i in range(1, len(l) - 1) if l[i] < l[i - 1] and l[i] < l[i + 1])
    C["struct:keep_repeated"] = lambda l: (lambda c: tuple(x for x in l if c[x] > 1))(Counter(l))
    C["struct:keep_unique"] = lambda l: (lambda c: tuple(x for x in l if c[x] == 1))(Counter(l))
    C["agg:longest_run"] = lambda l: max((len(list(g)) for _, g in itertools.groupby(l)), default=0)
    C["agg:n_runs"] = lambda l: sum(1 for _ in itertools.groupby(l))
    C["agg:count_rises"] = lambda l: sum(1 for a, b in zip(l, l[1:]) if b > a)
    C["agg:count_falls"] = lambda l: sum(1 for a, b in zip(l, l[1:]) if b < a)
    for k in (1, 2, 3):
        C[f"agg:kth_largest_distinct{k}"] = (lambda k: lambda l: sorted(set(l))[-k] if len(set(l)) >= k else None)(k)
        C[f"agg:kth_smallest_distinct{k}"] = (lambda k: lambda l: sorted(set(l))[k - 1] if len(set(l)) >= k else None)(k)
    C["agg:sum_trimmed"] = lambda l: sum(sorted(l)[1:-1]) if len(l) > 2 else None
    C["agg:sum_even_pos"] = lambda l: sum(l[::2])
    C["agg:sum_odd_pos"] = lambda l: sum(l[1::2])
    C["struct:trim"] = lambda l: tuple(l[1:-1]) if len(l) > 2 else None
    return C


def _zigzag(s):
    out, i, j = [], 0, len(s) - 1
    while i <= j:
        out.append(s[i]); i += 1
        if i <= j:
            out.append(s[j]); j -= 1
    return out


def _split(l, sep):
    g, out = [], []
    for x in l:
        if x == sep:
            out.append(g); g = []
        else:
            g.append(x)
    out.append(g)
    return out


@functools.lru_cache(None)
def mined_ops_r7():
    ops = dict(mined_ops_r4())
    seen = {tuple(freeze(v[1](p)) for p in PROBE_LIST) for k, v in ops.items() if v[0] == "list"}
    for n, v in _guarded_dedupe(_list_grammar(), PROBE_LIST, "list").items():
        sig = tuple(freeze(v[1](p)) for p in PROBE_LIST)
        if sig in seen:
            continue
        seen.add(sig)
        ops["lg:" + n] = v
    return ops
