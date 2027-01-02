"""Bottom-up enumerative synthesis of Python expressions from examples.

Every candidate term carries its value in every context (one context per
example, or per list element for lambda bodies). Terms with identical value
vectors are merged, keeping the cheapest (observational equivalence).
Costs come from `costs`, a dict op-name -> integer cost, so a text prior can
make operations the description mentions cheaper.

Higher-order terms (map, filter, sum over, count, any/all, sorted by key,
max/min by key, join) are built by enumerating lambda bodies over the
elements of cheap iterables, then regrouping their values per example.
"""
import itertools
import re
import math
import time
import collections
import statistics

INF = float("inf")


class _Err:
    __slots__ = ()

    def __repr__(self):
        return "ERR"


ERR = _Err()


def vtype(v):
    t = type(v)
    if t is bool:
        return "bool"
    if t is int:
        return "int"
    if t is float:
        return "float"
    if t is str:
        return "str"
    if t is list:
        return "list"
    if t is tuple:
        return "tuple"
    if t is dict:
        return "dict"
    if t is set:
        return "set"
    if v is None:
        return "none"
    return None


def vectype(vals):
    ts = set(vtype(v) for v in vals if v is not ERR)
    if len(ts) == 1:
        t = ts.pop()
        return t
    if ts <= {"int", "float"}:
        return "float"
    return None


def small(v):
    t = type(v)
    if t is int:
        return -10 ** 30 < v < 10 ** 30
    if t is float:
        return v == v and abs(v) < 1e300
    if t in (str, list, tuple, dict, set):
        return len(v) <= 3000
    return True


def _has_err(xs):
    for x in xs:
        if x is ERR:
            return True
    return False


def key_of(typ, vals):
    try:
        return (typ, hash(vals), repr(vals))
    except TypeError:
        return (typ, repr(vals))


class Term:
    __slots__ = ("expr", "vals", "typ", "cost", "uses", "rank", "miss")

    def __init__(self, expr, vals, typ, cost, uses=frozenset()):
        self.expr = expr
        self.vals = vals
        self.typ = typ
        self.cost = cost
        self.uses = uses

    def __repr__(self):
        return f"<{self.expr} :{self.typ} c={self.cost}>"


N = frozenset({"int", "float"})
I = frozenset({"int"})
S = frozenset({"str"})
L = frozenset({"list"})
T = frozenset({"tuple"})
B = frozenset({"bool"})
D = frozenset({"dict"})
ST = frozenset({"set"})
SEQ = frozenset({"list", "tuple", "str"})
LT = frozenset({"list", "tuple"})
COLL = frozenset({"list", "tuple", "str", "set", "dict"})
NB = frozenset({"int", "float", "bool"})
ANY = frozenset({"int", "float", "str", "list", "tuple", "bool", "dict", "set"})
HASH = frozenset({"int", "float", "str", "bool", "tuple"})


def _sum(x):
    return sum(x)


def _safe_pow(a, b):
    if abs(b) > 64 or abs(a) > 10 ** 6:
        raise ValueError
    return a ** b


def _fact(n):
    if n > 300:
        raise ValueError
    return math.factorial(n)


def _mul_seq(a, n):
    if n * len(a) > 3000:
        raise ValueError
    return a * n


def _most_common(x):
    return collections.Counter(x).most_common(1)[0][0]


def _mode_count(x):
    return collections.Counter(x).most_common(1)[0][1]


def _range(a, b):
    if b - a > 3000:
        raise ValueError
    return list(range(a, b))


def _flatten(x):
    out = []
    for e in x:
        if type(e) not in (list, tuple):
            raise TypeError
        out.extend(e)
    return out


def _is_prime(n):
    if n < 2:
        return False
    if n > 10 ** 12:
        raise ValueError
    k = 2
    while k * k <= n:
        if n % k == 0:
            return False
        k += 1
    return True


# (name, argtypes, fn, fmt, base_cost, commutative)
OPS = [
    # ---- numbers
    ("add", (N, N), lambda a, b: a + b, "({} + {})", 1, True),
    ("sub", (N, N), lambda a, b: a - b, "({} - {})", 1, False),
    ("mul", (N, N), lambda a, b: a * b, "({} * {})", 1, True),
    ("div", (N, N), lambda a, b: a / b, "({} / {})", 1, False),
    ("floordiv", (N, N), lambda a, b: a // b, "({} // {})", 1, False),
    ("mod", (N, N), lambda a, b: a % b, "({} % {})", 1, False),
    ("pow", (N, N), _safe_pow, "({} ** {})", 1, False),
    ("neg", (N,), lambda a: -a, "(-{})", 1, False),
    ("abs", (N,), abs, "abs({})", 1, False),
    ("max2", (N, N), max, "max({}, {})", 2, True),
    ("min2", (N, N), min, "min({}, {})", 2, True),
    ("int", (frozenset({"float", "str", "bool"}),), int, "int({})", 1, False),
    ("float", (frozenset({"int", "str"}),), float, "float({})", 2, False),
    ("round", (frozenset({"float"}),), round, "round({})", 1, False),
    ("round2", (frozenset({"float"}), I), round, "round({}, {})", 2, False),
    ("str", (frozenset({"int", "float", "bool", "list", "tuple"}),), str, "str({})", 1, False),
    ("sqrt", (N,), math.sqrt, "math.sqrt({})", 2, False),
    ("floor", (frozenset({"float"}),), math.floor, "math.floor({})", 2, False),
    ("ceil", (frozenset({"float"}),), math.ceil, "math.ceil({})", 2, False),
    ("factorial", (I,), _fact, "math.factorial({})", 2, False),
    ("gcd", (I, I), math.gcd, "math.gcd({}, {})", 2, True),
    ("lcm", (I, I), math.lcm, "math.lcm({}, {})", 2, True),
    ("comb", (I, I), lambda a, b: math.comb(a, b) if a < 500 else 1 / 0, "math.comb({}, {})", 2, False),
    ("log", (N,), math.log, "math.log({})", 2, False),
    ("log2", (N,), math.log2, "math.log2({})", 2, False),
    ("log10", (N,), math.log10, "math.log10({})", 2, False),
    ("bin", (I,), lambda a: bin(a)[2:], "bin({})[2:]", 2, False),
    ("hex", (I,), lambda a: hex(a)[2:], "hex({})[2:]", 2, False),
    ("oct", (I,), lambda a: oct(a)[2:], "oct({})[2:]", 2, False),
    ("frombin", (S,), lambda a: int(a, 2), "int({}, 2)", 2, False),
    ("isprime", (I,), _is_prime, "(all({0} % k for k in range(2, int({0} ** 0.5) + 1)) and {0} > 1)", 3, False),
    ("band", (I, I), lambda a, b: a & b, "({} & {})", 2, True),
    ("bor", (I, I), lambda a, b: a | b, "({} | {})", 2, True),
    ("bxor", (I, I), lambda a, b: a ^ b, "({} ^ {})", 2, True),
    ("lshift", (I, I), lambda a, b: a << b if 0 <= b < 64 else 1 / 0, "({} << {})", 2, False),
    ("rshift", (I, I), lambda a, b: a >> b, "({} >> {})", 2, False),
    ("chr", (I,), chr, "chr({})", 2, False),
    ("ord", (S,), ord, "ord({})", 2, False),
    ("rangelist", (I,), lambda a: _range(0, a), "list(range({}))", 2, False),
    ("rangelist2", (I, I), _range, "list(range({}, {}))", 2, False),
    # ---- comparisons / logic
    ("eq", (ANY, ANY), lambda a, b: a == b, "({} == {})", 1, True),
    ("ne", (ANY, ANY), lambda a, b: a != b, "({} != {})", 1, True),
    ("lt", (frozenset({"int", "float", "str"}), frozenset({"int", "float", "str"})), lambda a, b: a < b, "({} < {})", 1, False),
    ("le", (frozenset({"int", "float", "str"}), frozenset({"int", "float", "str"})), lambda a, b: a <= b, "({} <= {})", 1, False),
    ("and", (B, B), lambda a, b: a and b, "({} and {})", 1, True),
    ("or", (B, B), lambda a, b: a or b, "({} or {})", 1, True),
    ("not", (B,), lambda a: not a, "(not {})", 1, False),
    ("in", (HASH, COLL), lambda a, b: a in b, "({} in {})", 1, False),
    ("notin", (HASH, COLL), lambda a, b: a not in b, "({} not in {})", 2, False),
    ("ifelse", (B, ANY, ANY), lambda c, a, b: a if c else b, "({1} if {0} else {2})", 2, False),
    # ---- sequences
    ("len", (COLL,), len, "len({})", 1, False),
    ("sum", (LT,), _sum, "sum({})", 1, False),
    ("max", (frozenset({"list", "tuple", "str", "set"}),), max, "max({})", 1, False),
    ("min", (frozenset({"list", "tuple", "str", "set"}),), min, "min({})", 1, False),
    ("sorted", (COLL,), sorted, "sorted({})", 1, False),
    ("sortedrev", (COLL,), lambda a: sorted(a, reverse=True), "sorted({}, reverse=True)", 2, False),
    ("rev", (SEQ,), lambda a: a[::-1], "{}[::-1]", 1, False),
    ("set", (frozenset({"list", "tuple", "str"}),), set, "set({})", 1, False),
    ("sortedset", (frozenset({"list", "tuple", "str", "set"}),), lambda a: sorted(set(a)), "sorted(set({}))", 2, False),
    ("nuniq", (frozenset({"list", "tuple", "str"}),), lambda a: len(set(a)), "len(set({}))", 2, False),
    ("dedup", (frozenset({"list", "tuple", "str"}),), lambda a: list(dict.fromkeys(a)), "list(dict.fromkeys({}))", 2, False),
    ("list", (frozenset({"str", "tuple", "set", "dict"}),), list, "list({})", 1, False),
    ("tuple", (frozenset({"list", "str", "set"}),), tuple, "tuple({})", 1, False),
    ("first", (SEQ,), lambda a: a[0], "{}[0]", 1, False),
    ("last", (SEQ,), lambda a: a[-1], "{}[-1]", 1, False),
    ("tail", (SEQ,), lambda a: a[1:], "{}[1:]", 1, False),
    ("init", (SEQ,), lambda a: a[:-1], "{}[:-1]", 1, False),
    ("evens", (SEQ,), lambda a: a[::2], "{}[::2]", 2, False),
    ("odds", (SEQ,), lambda a: a[1::2], "{}[1::2]", 2, False),
    ("index", (SEQ, I), lambda a, i: a[i], "{}[{}]", 1, False),
    ("take", (SEQ, I), lambda a, i: a[:i], "{}[:{}]", 1, False),
    ("drop", (SEQ, I), lambda a, i: a[i:], "{}[{}:]", 1, False),
    ("slice", (SEQ, I, I), lambda a, i, j: a[i:j], "{}[{}:{}]", 2, False),
    ("concat", (SEQ, SEQ), lambda a, b: a + b if type(a) is type(b) else 1 / 0, "({} + {})", 1, False),
    ("repeat", (SEQ, I), _mul_seq, "({} * {})", 2, False),
    ("count", (SEQ, ANY), lambda a, b: a.count(b), "{}.count({})", 1, False),
    ("indexof", (SEQ, ANY), lambda a, b: a.index(b), "{}.index({})", 2, False),
    ("prod", (LT,), math.prod, "math.prod({})", 2, False),
    ("mean", (LT,), statistics.mean, "statistics.mean({})", 2, False),
    ("median", (LT,), statistics.median, "statistics.median({})", 2, False),
    ("any", (LT,), any, "any({})", 2, False),
    ("all", (LT,), all, "all({})", 2, False),
    ("mostcommon", (frozenset({"list", "tuple", "str"}),), _most_common, "collections.Counter({}).most_common(1)[0][0]", 2, False),
    ("modecount", (frozenset({"list", "tuple", "str"}),), _mode_count, "collections.Counter({}).most_common(1)[0][1]", 3, False),
    ("flatten", (LT,), _flatten, "[y for x in {} for y in x]", 2, False),
    ("listwrap", (ANY,), lambda a: [a], "[{}]", 2, False),
    ("pair", (ANY, ANY), lambda a, b: (a, b), "({}, {})", 2, False),
    ("zip", (LT, LT), lambda a, b: list(zip(a, b)), "list(zip({}, {}))", 2, False),
    ("setand", (frozenset({"list", "tuple", "str", "set"}),) * 2, lambda a, b: set(a) & set(b), "(set({}) & set({}))", 2, True),
    ("setor", (frozenset({"list", "tuple", "str", "set"}),) * 2, lambda a, b: set(a) | set(b), "(set({}) | set({}))", 2, True),
    ("setsub", (frozenset({"list", "tuple", "str", "set"}),) * 2, lambda a, b: set(a) - set(b), "(set({}) - set({}))", 2, False),
    ("setxor", (frozenset({"list", "tuple", "str", "set"}),) * 2, lambda a, b: set(a) ^ set(b), "(set({}) ^ set({}))", 2, True),
    ("sublist", (LT, LT), lambda a, b: set(a) <= set(b), "set({}).issubset({})", 2, False),
    # ---- strings
    ("upper", (S,), str.upper, "{}.upper()", 1, False),
    ("lower", (S,), str.lower, "{}.lower()", 1, False),
    ("swapcase", (S,), str.swapcase, "{}.swapcase()", 2, False),
    ("title", (S,), str.title, "{}.title()", 2, False),
    ("capitalize", (S,), str.capitalize, "{}.capitalize()", 2, False),
    ("strip", (S,), str.strip, "{}.strip()", 2, False),
    ("split", (S,), str.split, "{}.split()", 1, False),
    ("splitby", (S, S), lambda a, b: a.split(b), "{}.split({})", 2, False),
    ("join", (S, LT), lambda s, l: s.join(l), "{}.join({})", 1, False),
    ("isdigit", (S,), str.isdigit, "{}.isdigit()", 2, False),
    ("isalpha", (S,), str.isalpha, "{}.isalpha()", 2, False),
    ("isupper", (S,), str.isupper, "{}.isupper()", 2, False),
    ("islower", (S,), str.islower, "{}.islower()", 2, False),
    ("isspace", (S,), str.isspace, "{}.isspace()", 2, False),
    ("startswith", (S, S), str.startswith, "{}.startswith({})", 2, False),
    ("endswith", (S, S), str.endswith, "{}.endswith({})", 2, False),
    ("find", (S, S), str.find, "{}.find({})", 2, False),
    ("replace", (S, S, S), str.replace, "{}.replace({}, {})", 2, False),
    ("remove", (S, S), lambda a, b: a.replace(b, ""), "{}.replace({}, '')", 2, False),
    # ---- dicts
    ("keys", (D,), lambda d: list(d.keys()), "list({}.keys())", 2, False),
    ("values", (D,), lambda d: list(d.values()), "list({}.values())", 2, False),
    ("items", (D,), lambda d: sorted(d.items()), "sorted({}.items())", 2, False),
    ("getkey", (D, HASH), lambda d, k: d[k], "{}[{}]", 1, False),
    ("argmax", (D,), lambda d: max(d, key=d.get), "max({0}, key={0}.get)", 2, False),
    ("counter", (frozenset({"list", "tuple", "str"}),), lambda a: dict(collections.Counter(a)), "dict(collections.Counter({}))", 2, False),
    ("dictmerge", (D, D), lambda a, b: {**a, **b}, "{{**{}, **{}}}", 2, False),
    ("dictzip", (LT, LT), lambda a, b: dict(zip(a, b)), "dict(zip({}, {}))", 2, False),
    ("combos", (LT, I), lambda a, k: list(itertools.combinations(a, k)) if len(a) <= 12 else 1 / 0,
     "list(itertools.combinations({}, {}))", 2, False),
    ("combrep", (LT, I), lambda a, k: list(itertools.combinations_with_replacement(a, k)) if len(a) <= 8 else 1 / 0,
     "list(itertools.combinations_with_replacement({}, {}))", 2, False),
    ("perms", (LT,), lambda a: list(itertools.permutations(a)) if len(a) <= 6 else 1 / 0,
     "list(itertools.permutations({}))", 3, False),
    ("strjoinmap", (S, LT), lambda s, l: s.join(map(str, l)), "{}.join(map(str, {}))", 2, False),
    ("fmt", (S, ANY), lambda f, x: f.format(x), "{}.format({})", 2, False),
    ("pairsum", (LT,), lambda a: [x + y for x, y in zip(a, a[1:])], "[x + y for x, y in zip({0}, {0}[1:])]", 2, False),
    ("pairdiff", (LT,), lambda a: [y - x for x, y in zip(a, a[1:])], "[y - x for x, y in zip({0}, {0}[1:])]", 2, False),
    ("isqrt", (I,), math.isqrt, "math.isqrt({})", 2, False),
    ("divisors", (I,), lambda n: [d for d in range(1, n + 1) if n % d == 0] if 0 < n <= 10 ** 6 else 1 / 0,
     "[d for d in range(1, {0} + 1) if {0} % d == 0]", 2, False),
    ("digits", (I,), lambda n: [int(c) for c in str(abs(n))], "[int(c) for c in str(abs({}))]", 2, False),
    ("cumsum", (LT,), lambda a: list(itertools.accumulate(a)), "list(itertools.accumulate({}))", 2, False),
    ("chunks", (LT, I), lambda a, k: [a[i:i + k] for i in range(0, len(a), k)] if k > 0 else 1 / 0,
     "[{0}[i:i + {1}] for i in range(0, len({0}), {1})]", 2, False),
    ("everynth", (LT, I), lambda a, k: [a[i::k] for i in range(k)] if 0 < k <= len(a) else 1 / 0,
     "[{0}[i::{1}] for i in range({1})]", 2, False),
    ("rotate", (SEQ, I), lambda a, k: a[-k:] + a[:-k] if a else a, "({0}[-{1}:] + {0}[:-{1}])", 2, False),
    ("rotatel", (SEQ, I), lambda a, k: a[k:] + a[:k], "({0}[{1}:] + {0}[:{1}])", 2, False),
    ("isupperc", (S,), lambda s: sum(c.isupper() for c in s), "sum(c.isupper() for c in {})", 3, False),
    ("re_findall_words", (S,), lambda s: __import__("re").findall(r"[A-Za-z]+", s),
     "re.findall(r'[A-Za-z]+', {})", 3, False),
    ("re_findall_nums", (S,), lambda s: [int(x) for x in __import__("re").findall(r"\d+", s)],
     "[int(x) for x in re.findall(r'\\d+', {})]", 3, False),
    ("splitupper", (S,), lambda s: __import__("re").findall(r"[A-Z][^A-Z]*", s), "re.findall(r'[A-Z][^A-Z]*', {})", 3, False),
]

OPS_BY_NAME = {o[0]: o for o in OPS}

# Higher-order forms. Each takes (iterable term, body term(s)) and needs a
# body type. cost is added to iterable cost + body cost.
HOFS = {
    "map": 1, "maptuple": 2, "filter": 1, "sum": 1, "count": 1, "any": 2, "all": 2,
    "maxof": 2, "minof": 2, "joinmap": 1, "joinfilter": 1, "sortkey": 2, "maxkey": 2,
    "minkey": 2, "mapfilter": 2, "sumfilter": 2, "sortkeyrev": 3, "filtertuple": 2,
    "prodof": 2,
}


class Budget(Exception):
    pass


class Search:
    """Enumerate expressions over `contexts` (list of dicts var -> value)."""

    def __init__(self, contexts, variables, constants, costs, target=None, cmp="eq",
                 max_cost=10, deadline=None, depth=1, max_terms=400000, elemvar="x",
                 hof_body_cost=6, outer=None, banned=frozenset(), n_real=None):
        self.contexts = contexts
        self.n = len(contexts)
        self.n_real = self.n if n_real is None else n_real
        self.costs = costs
        self.target = target
        self.cmp = cmp
        self.max_cost = max_cost
        self.deadline = deadline or (time.process_time() + 10)
        self.depth = depth
        self.max_terms = max_terms
        self.elemvar = elemvar
        self.hof_body_cost = hof_body_cost
        self.banned = banned
        self.bank = collections.defaultdict(lambda: collections.defaultdict(list))
        self.seen = {}
        self.pending = collections.defaultdict(list)
        self.npending = 0
        self.nterms = 0
        self.napplied = 0  # well-typed programs built; nterms of them were kept (distinct behaviour)
        self.solutions = []
        self.target_typ = vectype(target) if target is not None else None
        self.accept = None
        self.trusted = None  # solutions only stop the search once one of them is trusted
        for name, vcost in variables:
            vals = tuple(c[name] for c in contexts)
            typ = vectype(vals)
            if typ:
                self._add(Term(name, vals, typ, vcost, frozenset([name])))
        for val, ccost in constants:
            vals = (val,) * self.n
            typ = vtype(val)
            if typ:
                self._add(Term(repr(val), vals, typ, ccost))
        self.ops = []
        for o in OPS:
            if o[0] in banned:
                continue
            c = costs.get(o[0], o[4])
            if c is None:
                continue
            self.ops.append((o[0], o[1], o[2], o[3], max(1, c), o[5]))

    # ------------------------------------------------------------ bank
    def _add(self, t):
        k = key_of(t.typ, t.vals)
        old = self.seen.get(k)
        if old is not None and old.cost <= t.cost:
            return False
        self.seen[k] = t
        self.bank[t.cost][t.typ].append(t)
        self.nterms += 1
        if self.target is not None and t.uses and self._matches(t):
            if not self._constant(t) and (self.accept is None or self.accept(t)):
                self.solutions.append(t)
        return True

    def _constant(self, t):
        ok = [v for v in t.vals if v is not ERR]
        if len(ok) <= self.n_real:
            return False  # cannot tell
        r0 = repr(ok[0])
        return all(repr(v) == r0 for v in ok[1:])

    def probe_errors(self, t):
        return sum(1 for v in t.vals[self.n_real:] if v is ERR)

    def _matches(self, t):
        tgt = self.target
        if self.n_real != self.n:
            t = Term(t.expr, t.vals[:self.n_real], vectype(t.vals[:self.n_real]), t.cost, t.uses)
        if self.cmp == "set":
            try:
                return all(set(a) == set(b) for a, b in zip(t.vals, tgt))
            except TypeError:
                return False
        if self.cmp == "close":
            try:
                return all(abs(a - b) <= 1e-3 * max(1, abs(b)) for a, b in zip(t.vals, tgt))
            except TypeError:
                return False
        if self.cmp in ("truthy", "falsy"):
            return t.typ == "bool" and all(a == b for a, b in zip(t.vals, tgt))
        tt = self.target_typ
        if t.typ != tt:
            if not ({t.typ, tt} <= {"int", "float"}):
                return False
        try:
            return all(type(a) == type(b) or {vtype(a), vtype(b)} <= {"int", "float"}
                       for a, b in zip(t.vals, tgt)) and t.vals == tgt
        except Exception:
            return False

    def terms(self, cost, types):
        b = self.bank.get(cost)
        if not b:
            return []
        if len(types) == 1:
            return b.get(next(iter(types)), [])
        out = []
        for ty in types:
            v = b.get(ty)
            if v:
                out.extend(v)
        return out

    # ------------------------------------------------------------ apply
    def _apply(self, op, args, cost):
        name, _, fn, fmt, _, _ = op
        nr = self.n_real
        try:
            if nr == self.n:
                vals = tuple(fn(*xs) for xs in zip(*[a.vals for a in args]))
            else:
                vals = [fn(*xs) for xs in zip(*[a.vals[:nr] for a in args])]
        except MemoryError:
            import memwatch
            memwatch.hit()
            return
        except Exception:
            return
        if nr != self.n:
            for xs in zip(*[a.vals[nr:] for a in args]):
                if _has_err(xs):
                    vals.append(ERR)
                    continue
                try:
                    v = fn(*xs)
                    vals.append(v if small(v) else ERR)
                except Exception:
                    vals.append(ERR)
            vals = tuple(vals)
        typ = vectype(vals)
        if typ is None:
            return
        for v in vals[:nr]:
            if not small(v):
                return
        uses = frozenset().union(*[a.uses for a in args])
        if not uses:
            return  # constant expression: skip (constants come from the pool)
        expr = fmt.format(*[a.expr for a in args])
        self.napplied += 1
        self._add(Term(expr, vals, typ, cost, uses))

    def _level(self, c):
        for t in self.pending.pop(c, []):
            self._add(t)
        for op in self.ops:
            name, argt, fn, fmt, oc, comm = op
            rest = c - oc
            k = len(argt)
            if rest < k:
                continue
            for parts in _compositions(rest, k):
                if comm and k == 2 and parts[0] > parts[1]:
                    continue
                pools = [self.terms(p, argt[j]) for j, p in enumerate(parts)]
                if not all(pools):
                    continue
                if k == 1:
                    for a in pools[0]:
                        self._apply(op, (a,), c)
                elif k == 2:
                    same = comm and parts[0] == parts[1] and argt[0] == argt[1]
                    for ia, a in enumerate(pools[0]):
                        if self.nterms > self.max_terms:
                            raise Budget
                        if time.process_time() > self.deadline:
                            raise Budget
                        for b in (pools[1][ia:] if same else pools[1]):
                            self._apply(op, (a, b), c)
                else:
                    cnt = 0
                    for a in pools[0]:
                        if time.process_time() > self.deadline:
                            raise Budget
                        for b in pools[1]:
                            for d in pools[2]:
                                self._apply(op, (a, b, d), c)
                                cnt += 1
                                if cnt % 4096 == 0 and time.process_time() > self.deadline:
                                    raise Budget
                    if self.nterms > self.max_terms:
                        raise Budget

    def run(self, stop_on_solution=True, extra_after=0):
        """Enumerate cost levels 1..max_cost. Returns solutions list."""
        found_at = None
        try:
            for c in range(1, self.max_cost + 1):
                if time.process_time() > self.deadline:
                    break
                self._level(c)
                if self.solutions and found_at is None and (
                        self.trusted is None or any(self.trusted(t) for t in self.solutions)):
                    found_at = c
                if found_at is not None and stop_on_solution and c >= found_at + extra_after:
                    break
        except Budget:
            pass
        except MemoryError:
            import memwatch
            memwatch.hit()
        return self.solutions

    def all_terms(self):
        for c in sorted(self.bank):
            for ty, ts in self.bank[c].items():
                for t in ts:
                    if self.seen.get(key_of(t.typ, t.vals)) is t:
                        yield t


def _compositions(n, k):
    if k == 1:
        yield (n,)
        return
    for i in range(1, n - k + 2):
        for rest in _compositions(n - i, k - 1):
            yield (i,) + rest


# ---------------------------------------------------------------- higher-order
ELEM_NAMES = ["x", "y", "z", "e", "w", "u", "v", "t"]
IDX_NAMES = ["i", "j", "k", "m"]


def _fresh(pool, taken):
    for n in pool:
        if n not in taken:
            return n
    raise ValueError


def iterables_for(search, params_typed, taken):
    """Cheap iterable sources: (render, cost, per-context element lists, unpack_names)."""
    out = []
    ctxs = search.contexts
    for name, cost in params_typed:
        vals = [c[name] for c in ctxs]
        typ = vectype(tuple(vals))
        if typ in ("list", "tuple", "str"):
            out.append((name, cost, [list(v) for v in vals], None))
        elif typ == "dict":
            out.append((name, cost, [list(v) for v in vals], None))
        elif typ == "int" and all(0 <= v for v in vals):
            out.append((f"str({name})", cost + 1, [list(str(v)) for v in vals], None))
            if all(v <= 2000 for v in vals):
                out.append((f"range({name})", cost + 1, [list(range(v)) for v in vals], None))
                out.append((f"range(1, {name} + 1)", cost + 2, [list(range(1, v + 1)) for v in vals], None))
        elif typ == "int":
            out.append((f"str(abs({name}))", cost + 2, [list(str(abs(v))) for v in vals], None))
        if typ == "str":
            out.append((f"{name}.split()", cost + 1, [v.split() for v in vals], None))
    # zip of two sequence params
    seqs = [(n, c) for n, c in params_typed
            if vectype(tuple(ctx[n] for ctx in ctxs)) in ("list", "tuple", "str")]
    for n, c in seqs:
        vals = [ctx[n] for ctx in ctxs]
        if all(len(v) <= 60 for v in vals):
            out.append((f"itertools.combinations({n}, 2)", c + 2,
                        [list(itertools.combinations(v, 2)) for v in vals], 2))
        out.append((f"zip({n}, {n}[1:])", c + 2, [list(zip(v, v[1:])) for v in vals], 2))
    ints = [(n, c) for n, c in params_typed if vectype(tuple(ctx[n] for ctx in ctxs)) == "int"]
    for (a, ca), (b, cb) in itertools.permutations(ints, 2):
        vals = [(ctx[a], ctx[b]) for ctx in ctxs]
        if all(0 <= y - x <= 2000 for x, y in vals):
            out.append((f"range({a}, {b} + 1)", ca + cb + 2, [list(range(x, y + 1)) for x, y in vals], None))
    for (a, ca), (b, cb) in itertools.permutations(seqs, 2):
        if a < b:
            out.append((f"zip({a}, {b})", ca + cb + 1,
                        [list(zip(c[a], c[b])) for c in ctxs], 2))
    return out


def add_hofs(search, params_typed, body_costs, consts, depth, taken, sub_time, max_body=5,
             aggregates_only=False, max_elems=1500, deadline=None):
    ctxs = search.contexts
    deadline = min(deadline or search.deadline, search.deadline)
    srcs = iterables_for(search, params_typed, taken)
    srcs.sort(key=lambda s: (s[1], sum(len(e) for e in s[2])))
    for render, icost, elems, unpack in srcs:
        total = sum(len(e) for e in elems)
        if total == 0 or total > max_elems:
            continue
        if time.process_time() > deadline:
            return
        if unpack:
            vx = _fresh(ELEM_NAMES, taken)
            vy = _fresh(ELEM_NAMES, taken | {vx})
            evars = [vx, vy]
        else:
            vx = _fresh(ELEM_NAMES, taken)
            evars = [vx]
        vi = _fresh(IDX_NAMES, taken | set(evars))
        sub_ctx, groups = [], []
        for o, el in enumerate(elems):
            st = len(sub_ctx)
            for idx, e in enumerate(el):
                d = dict(ctxs[o])
                if unpack:
                    d[vx], d[vy] = e
                else:
                    d[vx] = e
                d[vi] = idx
                sub_ctx.append(d)
            groups.append((st, len(sub_ctx)))
        variables = [(v, 1) for v in evars] + [(vi, 3)] + [(n, c + 1) for n, c in params_typed]
        sub_real = groups[search.n_real - 1][1] if search.n_real > 0 else 0
        if sub_real == 0:
            continue
        sub = Search(sub_ctx, variables, consts, search.costs, max_cost=max_body, n_real=sub_real,
                     deadline=min(deadline, time.process_time() + sub_time),
                     max_terms=15000 if not aggregates_only else 4000,
                     banned=search.banned | {"ifelse", "pair", "zip", "rangelist2", "slice", "replace"})
        sub_taken = taken | set(evars) | {vi}
        if depth > 1:
            inner_params = [(v, 1) for v in evars]
            add_hofs(sub, inner_params, body_costs, consts, depth - 1, sub_taken, sub_time / 3, max_body=4,
                     aggregates_only=True, max_elems=400)
        sub.run(stop_on_solution=False)
        bodies = [t for t in sub.all_terms() if t.uses & set(evars)]
        bodies.sort(key=lambda t: t.cost)
        bodies = bodies[:(600 if aggregates_only else 4000)]
        iuses = frozenset(n for n, _ in params_typed if re.search(r"\b%s\b" % re.escape(n), render))
        local = frozenset(evars) | {vi}
        _emit_hofs(search, render, icost, elems, groups, bodies, evars, vi, unpack, body_costs, aggregates_only,
                   iuses, local)


def _it(render, evars, vi, uses, unpack):
    lhs = ", ".join(evars) if unpack else evars[0]
    if vi in uses:
        return f"for {vi}, {('(' + lhs + ')') if unpack else lhs} in enumerate({render})"
    return f"for {lhs} in {render}"


def _emit_hofs(search, render, icost, elems, groups, bodies, evars, vi, unpack, hc, agg, iuses, local):
    nr = search.n_real
    pend = search.pending

    def emit(expr, f, cost, uses, typ=None, need_real=None):
        """f(o, group_vals) -> value. Real contexts must succeed; probes may fail."""
        vals = []
        for o, p in enumerate(per_cur):
            if o < nr:
                try:
                    vals.append(f(o, p))
                except Exception:
                    return
            else:
                if _has_err(p):
                    vals.append(ERR)
                    continue
                try:
                    v = f(o, p)
                    vals.append(v if small(v) else ERR)
                except Exception:
                    vals.append(ERR)
        vals = tuple(vals)
        ty = typ or vectype(vals)
        if ty is None or search.npending > 40000:
            return
        search.npending += 1
        pend[cost].append(Term(expr, vals, ty, cost, (uses - local) | iuses))

    preds = [b for b in bodies if b.typ == "bool"][:60]
    for b in bodies:
        per_cur = [b.vals[s:e] for s, e in groups]
        base = icost + b.cost
        it = _it(render, evars, vi, b.uses, unpack)
        keyok = vi not in b.uses and not unpack and not agg
        lam = f"lambda {evars[0]}: {b.expr}"
        src = evars[0] if not unpack else "(" + ", ".join(evars) + ")"
        if not agg:
            emit(f"[{b.expr} {it}]", lambda o, p: list(p), base + hc["map"], b.uses, "list")
            emit(f"tuple({b.expr} {it})", lambda o, p: tuple(p), base + hc["maptuple"], b.uses, "tuple")
        if b.typ == "bool":
            if not agg:
                if not unpack and all(isinstance(x, str) for el in elems[:nr] for x in el):
                    emit(f"''.join({src} {it} if {b.expr})",
                         lambda o, p: "".join(e for e, k in zip(elems[o], p) if k), base + hc["joinfilter"], b.uses)
                emit(f"[{src} {it} if {b.expr}]",
                     lambda o, p: [e for e, k in zip(elems[o], p) if k], base + hc["filter"], b.uses, "list")
                emit(f"tuple({src} {it} if {b.expr})",
                     lambda o, p: tuple(e for e, k in zip(elems[o], p) if k), base + hc["filtertuple"], b.uses,
                     "tuple")
            emit(f"sum(1 {it} if {b.expr})", lambda o, p: sum(p), base + hc["count"], b.uses, "int")
            emit(f"any({b.expr} {it})", lambda o, p: any(p), base + hc["any"], b.uses, "bool")
            emit(f"all({b.expr} {it})", lambda o, p: all(p), base + hc["all"], b.uses, "bool")
        if b.typ in ("int", "float"):
            emit(f"sum({b.expr} {it})", lambda o, p: sum(p), base + hc["sum"], b.uses)
            emit(f"math.prod({b.expr} {it})", lambda o, p: math.prod(p), base + hc["prodof"], b.uses)
        if b.typ in ("int", "float", "str"):
            emit(f"max({b.expr} {it})", lambda o, p: max(p), base + hc["maxof"], b.uses)
            emit(f"min({b.expr} {it})", lambda o, p: min(p), base + hc["minof"], b.uses)
        if b.typ == "str":
            emit(f"''.join({b.expr} {it})", lambda o, p: "".join(p), base + hc["joinmap"], b.uses, "str")
        if keyok and b.typ in ("int", "float", "str", "bool", "tuple"):
            emit(f"sorted({render}, key={lam})", lambda o, p: _sorted_by(elems[o], p),
                 base + hc["sortkey"], b.uses, "list")
            emit(f"sorted({render}, key={lam}, reverse=True)", lambda o, p: _sorted_by(elems[o], p, True),
                 base + hc["sortkeyrev"], b.uses, "list")
            emit(f"max({render}, key={lam})", lambda o, p: elems[o][_argbest(p, max)], base + hc["maxkey"], b.uses)
            emit(f"min({render}, key={lam})", lambda o, p: elems[o][_argbest(p, min)], base + hc["minkey"], b.uses)
    # map / sum with a filter
    for b in ([] if agg else bodies[:80]):
        for pr in preds[:40]:
            if b is pr:
                continue
            uses = b.uses | pr.uses
            it = _it(render, evars, vi, uses, unpack)
            c = icost + b.cost + pr.cost
            per_cur = [tuple(zip(b.vals[s:e], pr.vals[s:e])) for s, e in groups]
            # flatten pairs for the ERR check
            per_cur = [tuple(x for pair in g for x in pair) for g in per_cur]
            emit(f"[{b.expr} {it} if {pr.expr}]", lambda o, p: [p[k] for k in range(0, len(p), 2) if p[k + 1]],
                 c + hc["mapfilter"], uses, "list")
            if b.typ in ("int", "float"):
                emit(f"sum({b.expr} {it} if {pr.expr})",
                     lambda o, p: sum(p[k] for k in range(0, len(p), 2) if p[k + 1]), c + hc["sumfilter"], uses)


def _scoped_term(local, iuses):
    def mk(expr, vals, typ, cost, uses):
        return globals()["Term"](expr, vals, typ, cost, (uses - local) | iuses)
    return mk


def _sorted_by(el, keys, rev=False):
    order = sorted(range(len(el)), key=lambda k: keys[k], reverse=rev)
    return [el[k] for k in order]


def _argbest(keys, f):
    best = f(keys)
    return keys.index(best)
