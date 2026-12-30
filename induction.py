"""Induce tuple programs by searching shared residuals across demonstrations."""

from collections import Counter
from itertools import combinations
from functools import lru_cache
import re


def slices():
    yield "x"
    yield "x[::-1]"
    for i in range(1, 11):
        for k in (i, -i):
            yield f"x[:{k}]"
            yield f"x[{k}:]"
            yield f'x[{k}:{k+1 or ""}]'
    for stride in (2, 3, 4, 5):
        for j in range(stride):
            yield f"x[{j}::{stride}]"
            yield f"x[{-1-j}::{-stride}]"
    for start in range(-7, 8):
        for end in range(-7, 9):
            if start and end and (start < end or start * end < 0):
                yield f"x[{start}:{end}]"


def expressions():
    yield from slices()
    for a in ("x[0]", "x[-1]", "min(x)", "max(x)"):
        yield f"x[{a}:{a}+1]"
        yield f"tuple(i for i,v in enumerate(x) if i and v=={a})"
        yield f"tuple(v for v in x if v!={a})"
    for expr in ("v%2", "i", "i+1", "x[0]", "x[-1]", "len(x)"):
        yield f"tuple(z for i,v in enumerate(x) for z in (v,{expr}))"
    for k in range(1, 11):
        yield f"tuple(v for v in x for _ in range(v))"
        yield f"tuple(v for i,v in enumerate(x) if i%{k}!=0)"
        yield f"tuple(v for i,v in enumerate(x) if (i+1)%{k}!=0)"
    for src in ("x", "tuple(sorted(x))", "tuple(dict.fromkeys(x))"):
        yield src
        for end in (
            "[:1]",
            "[-1:]",
            "[:2]",
            "[-2:]",
            "[1:]",
            "[:-1]",
            "[::-1]",
            "[::2]",
            "[1::2]",
        ):
            yield src + end
    yield "tuple(sorted(set(x)))"
    for n in (
        "len(x)",
        "sum(x)",
        "len(set(x))",
        "min(x)",
        "max(x)",
        "x[0]",
        "x[-1]",
        "len(x)//2",
    ):
        yield f"({n},)"
        yield f"x[:{n}]"
        yield f"x[{n}:]"
        yield f"({n},)*len(x)"
    for k in range(2, 11):
        yield f"x*{k}"
        yield f"x[:1]*{k}"
        yield f"x[-1:]*{k}"
        yield f"tuple(v for v in x for _ in range({k}))"
    for k in ["x[0]", "x[-1]", "min(x)", "max(x)", "len(x)", "i", "x[-i-1]"] + list(
        map(str, range(11))
    ):
        for op in ("==", "!=", "<", ">", "<=", ">="):
            yield f"tuple(v for i,v in enumerate(x) if v{op}{k})"
        for op in ("+", "-", "*", "%", "//"):
            yield f"tuple(v{op}{k} for i,v in enumerate(x))"
        for op in ("==", "!="):
            yield f"tuple(i for i,v in enumerate(x) if v{op}{k})"
    for k in range(1, 6):
        for cond in (f"x.count(v)=={k}", f"x.count(v)>{k}", f"v%{k}==0", f"v%{k}!=0"):
            yield f"tuple(v for v in x if {cond})"
        for op in ("+", "-", "*"):
            yield f"tuple(a{op}b for a,b in zip(x,x[{k}:]))"
    for end in ("len(x)", "x[0]", "x[-1]", "max(x)"):
        yield f"tuple(range({end}))"
        yield f"tuple(range(1,{end}+1))"
    for v in (
        "sum(x[:i+1])",
        "x[v]",
        "x[v-1]",
        "x.count(v)",
        "v*v",
        "abs(v-x[-i-1])",
        "i*v",
        "(i+1)*v",
    ):
        yield f"tuple({v} for i,v in enumerate(x))"


BASE = tuple(dict.fromkeys(expressions()))
SAFE = {
    s: f
    for s, f in vars(__import__("builtins")).items()
    if s in "tuple sorted set dict enumerate min max sum len range zip abs".split()
}


@lru_cache(maxsize=12000)
def compile_part(source):
    # Only this module's internal grammar generates source. Never compile benchmark text.
    return eval("lambda x: " + source, {"__builtins__": SAFE})


def compute(part, x):
    try:
        return compile_part(part)(x)
    except (ValueError, IndexError, ZeroDivisionError):
        return None


def run(program, x):
    if not program:
        return None
    parts = [compute(s, x) for s in program]
    return None if None in parts else sum(parts, ())


def pieces(pairs):
    targets = [y for _, y in pairs]
    if not any(targets):
        yield "()"
        return
    yield from BASE
    yield from arithmetic(pairs)
    shortest = min(targets, key=len)
    for length in range(1, len(shortest) + 1):
        for i in range(len(shortest) - length + 1):
            val = shortest[i : i + length]
            if all(
                any(y[j : j + length] == val for j in range(len(y) - length + 1))
                for y in targets
            ):
                yield repr(val)


def residual_search(pairs, depth, extra=()):
    """An edge emits a sequence on each example. Nodes are vectors of output cursors."""
    expected = tuple(y for _, y in pairs)
    end = tuple(map(len, expected))
    start = (0,) * len(pairs)
    if not any(end):
        return ("()",), 0
    edges = {}
    work = 0
    for program in list((p,) for p in pieces(pairs)) + list(extra):
        work += 1
        vals = []
        for x, y in pairs:
            v = run(program, x)
            if v is None or len(v) > len(y) or (v and v[0] not in y):
                break
            vals.append(v)
        else:
            if tuple(vals) == expected:
                return program, work
            if any(vals):
                edges.setdefault(tuple(vals), program)
    seen = {start}
    layer = {start: ()}
    for level in range(depth):
        new = {}
        for pos, prev in layer.items():
            for values, program in edges.items():
                work += 1
                if any(
                    y[i : i + len(v)] != v for y, i, v in zip(expected, pos, values)
                ):
                    continue
                nxt = tuple(i + len(v) for i, v in zip(pos, values))
                if nxt == end:
                    return prev + program, work
                if nxt not in seen:
                    seen.add(nxt)
                    new[nxt] = prev + program
        layer = new
        if not layer or len(seen) > 5000:
            break
    return None, work


def generalize(a, b):
    # Anti-unify two slice programs. Infer offsets, e.g. k, k+1 and -k.
    if len(a) != len(b) or len(a) < 2:
        return
    if not all(re.fullmatch(r"x(?:\[[0-9:\-]+\])?", p) for p in a + b):
        return
    split = lambda p: re.split(r"(-?\d+)", p)
    aa = list(map(split, a))
    bb = list(map(split, b))
    if any(l[::2] != r[::2] for l, r in zip(aa, bb)):
        return
    delta = [
        (int(x), int(y))
        for l, r in zip(aa, bb)
        for x, y in zip(l[1::2], r[1::2])
        if x != y
    ]
    if not delta:
        return
    u, v = delta[0]
    out = []
    for l, r in zip(aa, bb):
        terms = l[:]
        for i in range(1, len(l), 2):
            x, y = int(l[i]), int(r[i])
            if x == y:
                continue
            if abs(y - x) != abs(v - u):
                return
            sign = 1 if y - x == v - u else -1
            terms[i] = "{" + str(sign) + "," + str(x - sign * u) + "}"
        out.append("".join(terms))
    return tuple(out)


def expand(template, k):
    def fill(m):
        if type(k) is str:
            return f"({m[1]}*{k}+{m[2]})"
        return str(int(m[1]) * k + int(m[2]))

    return tuple(re.sub(r"\{(-?1),(-?\d+)\}", fill, p) for p in template)


def library(solutions):
    count = Counter()
    for a, b in combinations(dict.fromkeys(solutions), 2):
        t = generalize(a, b)
        if t:
            count[t] += 1
    return [t for t, n in count.most_common()]


def instantiate(templates):
    for t in templates:
        for k in range(1, 11):
            for value in (k, -k):
                p = expand(t, value)
                if all("::0]" not in s for s in p):
                    yield p


def arithmetic(pairs):
    """Solve for the bias from one observation. Check the entire expression downstream."""
    if not all(len(x) == len(y) for x, y in pairs):
        return
    v0, y0 = next(((x[0], y[0]) for x, y in pairs if x), (0, 0))
    for a in (1, 0, -1, 2, 3, 4, 5, 6, 7, 8, 9, 10):
        for b in (0, 1, -1, 2, 3, 4, 5):
            c = y0 - v0 * a
            yield f"tuple({a}*v+{b}*i+{c} for i,v in enumerate(x))"
    for d in range(2, 11):
        c = y0 - v0 // d
        yield f"tuple(v//{d}+{c} for v in x)"


def lift(solutions):
    """Factor learned programs into reusable operators. Preserve relative slice offsets."""
    operators = list(library(solutions))
    for p in dict.fromkeys(solutions):
        if len(p) < 2:
            continue
        # Lift a literal run to a variable sequence rather than storing task constants.
        if any(s.startswith("(") and re.fullmatch(r"\([0-9, ]+\)", s) for s in p):
            q = tuple("ARG" if re.fullmatch(r"\([0-9, ]+\)", s) else s for s in p)
            if q.count("ARG") == 1:
                operators.append(q)
        if all(re.fullmatch(r"x(?:\[[0-9:\-]+\])?", s) for s in p):
            for side in (1, -1):

                def shift(m):
                    n = int(m[0])
                    return str(n + side) if n * side > 0 else str(n)

                other = tuple(re.sub(r"-?\d+", shift, s) for s in p)
                q = generalize(p, other)
                if q:
                    operators.append(q)
    return list(dict.fromkeys(operators))


def propose(templates, pairs):
    for t in templates:
        if "ARG" in t:
            for part in pieces(pairs):
                if part.startswith("(") and re.fullmatch(r"\([0-9, ]+\)", part):
                    yield tuple(part if s == "ARG" else s for s in t)
        else:
            yield from instantiate([t])
            # Use the inferred index as a function of this input, not only a constant.
            for expr in (
                "x.index(max(x))",
                "x.index(min(x))",
                "x[0]",
                "x[-1]",
                "len(x)//2",
                "len(x)%2",
                "len(x)-1",
            ):
                yield expand(t, expr)


def induce(pairs, depth, templates=()):
    extra = list(dict.fromkeys(propose(templates, pairs)))
    p, work = residual_search(pairs, depth, extra)
    if p:
        return p, work
    # Permit a conditional when short or long inputs are unchanged.
    for op, default in [(">=", "x"), ("<=", "x"), (">=", "()")]:
        acted = [(x, y) for x, y in pairs if y != (x if default == "x" else ())]
        if len(acted) < 3:
            continue
        threshold = (min if op == ">=" else max)(len(x) for x, y in acted)
        subset = [
            (x, y)
            for x, y in pairs
            if (len(x) >= threshold if op == ">=" else len(x) <= threshold)
        ]
        if len(subset) == len(pairs):
            continue
        branch, n = residual_search(subset, depth, extra)
        work += n
        if branch:
            body = " + ".join(branch)
            return (f"({body} if len(x){op}{threshold} else {default})",), work
    return None, work
