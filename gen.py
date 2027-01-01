"""Typed random inputs for property-based and differential testing.

The solver only sees one or a few examples, so the input types are inferred
from the example arguments. `infer` turns each argument into a schema;
`generate` draws fresh argument tuples from the schemas, keeping simple
relations seen in the example (an int that equals a list's length, an int
that indexes a list, an element taken from a list, sorted lists, matrices
with equal row lengths). Small domains are also enumerated exhaustively
(`small_domain`), for bounded checks.
"""
import itertools
import random
import string

# ------------------------------------------------------------------ schemas


def _charset(s):
    cs = set()
    for c in s:
        if c.islower():
            cs.add("lower")
        elif c.isupper():
            cs.add("upper")
        elif c.isdigit():
            cs.add("digit")
        elif c == " ":
            cs.add("space")
        else:
            cs.add("punct")
    return frozenset(cs)


def infer(v, depth=0):
    """Schema of a value: a tuple whose first item is the kind."""
    t = type(v)
    if v is None:
        return ("none",)
    if t is bool:
        return ("bool",)
    if t is int:
        return ("int", v, v)
    if t is float:
        return ("float", v, v, _decimals(v))
    if t is str:
        words = len(v.split()) if " " in v.strip() else 0
        return ("str", _charset(v), len(v), len(v), words, v)
    if t in (list, tuple, set, frozenset):
        items = list(v)
        kind = {list: "list", tuple: "tuple", set: "set", frozenset: "set"}[t]
        if t is tuple and 1 <= len(items) <= 4 and len({_kind(x) for x in items}) > 1:
            return ("tuplefix", tuple(infer(x, depth + 1) for x in items))
        elem = None
        for x in items:
            elem = merge(elem, infer(x, depth + 1))
        sorted_flag = 0
        if kind != "set" and len(items) >= 3:
            try:
                if items == sorted(items):
                    sorted_flag = 1
                elif items == sorted(items, reverse=True):
                    sorted_flag = -1
            except TypeError:
                pass
        distinct = len(items) >= 2 and _distinct(items)
        return (kind, elem, len(items), len(items), sorted_flag, distinct)
    if t is dict:
        ks = vs = None
        for k, x in v.items():
            ks = merge(ks, infer(k, depth + 1))
            vs = merge(vs, infer(x, depth + 1))
        return ("dict", ks, vs, len(v), len(v))
    return ("opaque", repr(v))


def _distinct(items):
    try:
        return len(set(items)) == len(items)
    except TypeError:
        return False


def _kind(x):
    return infer(x)[0]


def _decimals(v):
    s = repr(v)
    if "e" in s or "." not in s:
        return 2
    return min(4, len(s.split(".")[1]))


def merge(a, b):
    """Least general schema covering both."""
    if a is None:
        return b
    if b is None:
        return a
    if a[0] != b[0]:
        kinds = {a[0], b[0]}
        if kinds == {"int", "float"}:
            lo = min(a[1], b[1])
            hi = max(a[2], b[2])
            dec = a[3] if a[0] == "float" else b[3]
            return ("float", lo, hi, dec)
        if kinds == {"tuple", "tuplefix"}:
            return a if a[0] == "tuple" else b
        if "mixed" in kinds:
            m = a if a[0] == "mixed" else b
            o = b if m is a else a
            return ("mixed", m[1] + (o,))
        return ("mixed", (a, b))
    k = a[0]
    if k == "int":
        return ("int", min(a[1], b[1]), max(a[2], b[2]))
    if k == "float":
        return ("float", min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
    if k == "str":
        return ("str", a[1] | b[1], min(a[2], b[2]), max(a[3], b[3]), max(a[4], b[4]), a[5])
    if k in ("list", "tuple", "set"):
        return (k, merge(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3]),
                a[4] if a[4] == b[4] else 0, a[5] and b[5])
    if k == "tuplefix":
        if len(a[1]) != len(b[1]):
            el = None
            for s in a[1] + b[1]:
                el = merge(el, s)
            return ("tuple", el, min(len(a[1]), len(b[1])), max(len(a[1]), len(b[1])), 0, False)
        return ("tuplefix", tuple(merge(x, y) for x, y in zip(a[1], b[1])))
    if k == "dict":
        return ("dict", merge(a[1], b[1]), merge(a[2], b[2]), min(a[3], b[3]), max(a[4], b[4]))
    if k == "mixed":
        return ("mixed", a[1] + b[1])
    return a


# ------------------------------------------------------------------ drawing

WORDS = ["python", "java", "code", "red", "green", "blue", "apple", "banana", "cat", "dog", "hello",
         "world", "data", "list", "sun", "moon", "tree", "a", "an", "the", "is", "program", "level",
         "noon", "abc", "xyz", "madam", "test", "string", "word"]


def _int(s, rng):
    lo, hi = s[1], s[2]
    if lo >= 0:
        top = max(hi * 2, 12) if hi < 1000 else hi * 2
        r = rng.random()
        if r < 0.15:
            return rng.randint(0, 3)
        if r < 0.75:
            return rng.randint(0, max(3, int(top)))
        return rng.randint(max(0, lo // 2), max(1, int(top)))
    span = max(abs(lo), abs(hi), 10)
    return rng.randint(-span, span)


def _float(s, rng):
    lo, hi, dec = s[1], s[2], s[3]
    span = max(abs(lo), abs(hi), 5.0)
    v = rng.uniform(0 if lo >= 0 else -span, span * 1.5)
    return round(v, dec)


def _chars(cs):
    pool = ""
    if "lower" in cs:
        pool += string.ascii_lowercase
    if "upper" in cs:
        pool += string.ascii_uppercase
    if "digit" in cs:
        pool += string.digits
    if "punct" in cs:
        pool += ".,!?-_#@"
    return pool or string.ascii_lowercase


def _str(s, rng, size):
    cs, lo, hi, words, sample = s[1], s[2], s[3], s[4], s[5]
    if words:
        n = rng.randint(1, max(2, min(8, words + 2)))
        ws = []
        for _ in range(n):
            w = rng.choice(WORDS)
            if "upper" in cs and rng.random() < 0.3:
                w = w.capitalize()
            ws.append(w)
        return " ".join(ws)
    pool = _chars(cs)
    if cs == frozenset({"digit"}) and set(sample) <= {"0", "1"}:
        pool = "01"
    n = rng.randint(0 if lo == 0 else 1, max(1, min(size, max(hi + 3, 6))))
    if rng.random() < 0.3 and sample:
        # a variation of the sample: keeps realistic structure
        base = list(sample)
        rng.shuffle(base)
        out = "".join(base[:n] if n <= len(base) else base + [rng.choice(pool) for _ in range(n - len(base))])
    else:
        out = "".join(rng.choice(pool) for _ in range(n))
    if "space" in cs and len(out) > 2 and rng.random() < 0.5:
        i = rng.randrange(1, len(out) - 1)
        out = out[:i] + " " + out[i + 1:]
    return out


def draw(s, rng, size=8):
    k = s[0]
    if k == "none":
        return None
    if k == "bool":
        return rng.random() < 0.5
    if k == "int":
        return _int(s, rng)
    if k == "float":
        return _float(s, rng)
    if k == "str":
        return _str(s, rng, size)
    if k == "tuplefix":
        return tuple(draw(x, rng, size) for x in s[1])
    if k in ("list", "tuple", "set"):
        elem, lo, hi, srt, distinct = s[1], s[2], s[3], s[4], s[5]
        if elem is None:
            return [] if k == "list" else (() if k == "tuple" else set())
        if k == "tuple" and lo == hi and lo <= 4:
            n = lo  # fixed-length tuples (pairs, triples) keep their length
        else:
            r = rng.random()
            if r < 0.08:
                n = 0
            elif r < 0.16:
                n = 1
            else:
                n = rng.randint(2, max(3, min(size, hi + 3)))
        if elem[0] in ("list", "tuple") and elem[2] == elem[3] and elem[1] is not None:
            # rectangular: every row has the same length
            w = elem[2] if (elem[0] == "tuple" and elem[2] <= 4) or rng.random() < 0.5 else \
                rng.randint(max(1, elem[2] - 1), elem[3] + 1)
            items = []
            for _ in range(n):
                row = [draw(elem[1], rng, 4) for _ in range(w)]
                items.append(row if elem[0] == "list" else tuple(row))
        else:
            items = [draw(elem, rng, max(2, size // 2)) for _ in range(n)]
        if distinct and elem[0] in ("int", "str") and rng.random() < 0.7:
            items = list(dict.fromkeys(items))
        elif rng.random() < 0.25 and len(items) >= 2:
            items[rng.randrange(len(items))] = items[0]  # force a duplicate
        if srt and rng.random() < 0.6:
            try:
                items = sorted(items, reverse=srt < 0)
            except TypeError:
                pass
        if k == "set":
            try:
                return set(items)
            except TypeError:
                return set()
        return items if k == "list" else tuple(items)
    if k == "dict":
        ks, vs, lo, hi = s[1], s[2], s[3], s[4]
        if ks is None:
            return {}
        n = rng.randint(0 if lo == 0 else 1, max(2, min(size, hi + 2)))
        d = {}
        for _ in range(n * 2):
            if len(d) >= n:
                break
            try:
                d[draw(ks, rng, 4)] = draw(vs, rng, 4)
            except TypeError:
                break
        return d
    if k == "mixed":
        return draw(rng.choice(s[1]), rng, size)
    return None


# ------------------------------------------------------------------ relations

def relations(args):
    """Simple relations between example arguments that generated inputs keep."""
    rel = []
    for i, a in enumerate(args):
        for j, b in enumerate(args):
            if i == j or type(b) is not int or isinstance(b, bool):
                continue
            if isinstance(a, (list, tuple, str)):
                if b == len(a):
                    rel.append(("len", j, i))
                elif 0 <= b < len(a) and len(a) > 1:
                    rel.append(("index", j, i))
    for i, a in enumerate(args):
        if isinstance(a, (list, tuple)) and a:
            for j, b in enumerate(args):
                if i != j and not isinstance(b, (list, tuple, dict)) and _safe_in(b, a):
                    if not any(r[1] == j for r in rel):
                        rel.append(("elem", j, i))
    return rel


def _safe_in(x, seq):
    try:
        return x in seq and not (type(x) is bool)
    except Exception:
        return False


def apply_relations(args, rel, rng):
    args = list(args)
    for kind, j, i in rel:
        a = args[i]
        if not isinstance(a, (list, tuple, str)):
            continue
        if kind == "len":
            args[j] = len(a)
        elif kind == "index":
            if len(a) == 0:
                return None
            args[j] = rng.randrange(len(a))
        elif kind == "elem":
            if len(a) == 0:
                return None
            args[j] = rng.choice(list(a)) if rng.random() < 0.75 else args[j]
    return tuple(args)


# ------------------------------------------------------------------ public

def schemas_for(examples):
    n = len(examples[0].args)
    sch = [None] * n
    for e in examples:
        if len(e.args) != n:
            continue
        for k, a in enumerate(e.args):
            sch[k] = merge(sch[k], infer(a))
    return sch


def generate(examples, n=32, seed=0, exhaustive=True):
    """Fresh argument tuples shaped like the examples (examples excluded)."""
    if not examples:
        return []
    rng = random.Random(seed)
    sch = schemas_for(examples)
    rel = relations(examples[0].args)
    if len(examples) > 1:
        rel = [r for r in rel if all(r in relations(e.args) for e in examples[1:])]
    seen = {repr(tuple(e.args)) for e in examples}
    out = []
    if exhaustive:
        for args in small_domain(sch, limit=n // 3):
            a2 = apply_relations(args, rel, rng) if rel else args
            if a2 is None:
                continue
            k = repr(a2)
            if k not in seen:
                seen.add(k)
                out.append(a2)
    tries = 0
    while len(out) < n and tries < n * 30:
        tries += 1
        size = 2 + (tries % 9)
        try:
            args = tuple(draw(s, rng, size) for s in sch)
        except (TypeError, ValueError, RecursionError):
            continue
        if rel:
            args = apply_relations(args, rel, rng)
            if args is None:
                continue
        k = repr(args)
        if k in seen:
            continue
        seen.add(k)
        out.append(args)
    return out


def small_domain(sch, limit=12):
    """Exhaustive small inputs for simple schemas (ints, short int lists, short strings)."""
    per = []
    for s in sch:
        k = s[0]
        if k == "int" and s[1] >= 0:
            per.append(list(range(0, 7)))
        elif k == "int":
            per.append(list(range(-3, 4)))
        elif k == "bool":
            per.append([False, True])
        elif k in ("list", "tuple") and s[1] is not None and s[1][0] == "int" and not (k == "tuple" and s[2] == s[3]):
            vals = [0, 1, 2] if s[1][1] >= 0 else [-1, 0, 2]
            opts = [[]] + [[a] for a in vals] + [list(p) for p in itertools.product(vals, repeat=2)]
            opts += [[2, 0, 1], [1, 1, 1], [0, 2, 2], [2, 1, 0]]
            per.append([o if k == "list" else tuple(o) for o in opts])
        elif k == "str" and not s[4]:
            pool = _chars(s[1])[:2] if "lower" not in s[1] else "ab"
            opts = [""] + list(pool) + ["".join(p) for p in itertools.product(pool, repeat=2)] + [pool * 2]
            per.append(opts)
        else:
            return []
    total = 1
    for p in per:
        total *= len(p)
    combos = list(itertools.product(*per))
    if total > limit:
        rng = random.Random(len(combos))
        combos = rng.sample(combos, limit)
    return [tuple(c) for c in combos]


if __name__ == "__main__":
    import tasks
    ts = [t for t in tasks.load("mbpp") if t.split == "dev"][:12]
    for t in ts:
        if not t.examples:
            continue
        print(t.description[:80], t.examples[0])
        for a in generate(t.examples, 6):
            print("   ", repr(a)[:150])
