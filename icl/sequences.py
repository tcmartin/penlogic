"""Sequence continuation in context: induction copying over representations, known-family recognition and
per-sequence fitting, chosen by prequential (rolling leave-future-out) checks on the sequence itself.

A sequence is a list of ints or of strings. predict_next(seq) -> Result.
"""
from fractions import Fraction
from itertools import product
import numpy as np
from .core import Result

MONTHS = "January February March April May June July August September October November December".split()
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
ALPHA = "abcdefghijklmnopqrstuvwxyz"


# ---------------------------------------------------------------- representations (what "fuzzy" matches over)
def rep_identity(s):
    return list(s), lambda prev, r: r


def rep_diff(s):
    if not all(isinstance(x, int) for x in s):
        return None
    return [s[i] - s[i - 1] for i in range(1, len(s))], lambda prev, r: prev[-1] + r


def rep_ratio(s):
    if not all(isinstance(x, int) and x != 0 for x in s):
        return None
    r = [Fraction(s[i], s[i - 1]) for i in range(1, len(s))]
    return r, lambda prev, q: (lambda v: int(v) if v.denominator == 1 else None)(prev[-1] * q)


def rep_cyclic(s):
    """Position in a known cycle (letters, months, days), as a step from the previous element."""
    for cyc in (ALPHA, ALPHA.upper(), MONTHS, DAYS):
        if all(isinstance(x, str) and x in cyc for x in s):
            L = list(cyc)
            st = [(L.index(s[i]) - L.index(s[i - 1])) % len(L) for i in range(1, len(s))]
            return st, lambda prev, r, L=L: L[(L.index(prev[-1]) + r) % len(L)]
    return None


REPS = {"id": rep_identity, "diff": rep_diff, "ratio": rep_ratio, "cyclic": rep_cyclic}


def induction_predict(r, min_len=1):
    """Longest earlier match of the current suffix (most recent on ties); predict what followed it.
    This is what a previous-token head plus an induction head compute. Returns (pred, match_len)."""
    n = len(r)
    best, bl = None, 0
    for i in range(n - 2, -1, -1):
        L = 0
        while L <= i and r[i - L] == r[n - 1 - L]:
            L += 1
        if L > bl:
            best, bl = r[i + 1], L
    return best, bl


# ---------------------------------------------------------------- predictors: seq -> next element or None
def p_induction(rep, min_len=2):
    def f(s):
        R = REPS[rep](s)
        if R is None:
            return None
        r, dec = R
        if len(r) < 2:
            return None
        p, L = induction_predict(r, min_len)
        if p is None or L < min_len:
            return None
        return dec(s, p)
    f.__name__ = f"induce@{rep}"
    return f


def p_constant_step(rep):
    """A constant representation (constant difference = arithmetic, constant ratio = geometric)."""
    def f(s):
        R = REPS[rep](s)
        if R is None:
            return None
        r, dec = R
        if len(r) >= 2 and all(x == r[-1] for x in r[-3:]):
            return dec(s, r[-1])
        return None
    f.__name__ = f"const@{rep}"
    return f


def p_linrec(order, const=True):
    """Fit a_n = c1 a_{n-1} + ... + cp a_{n-p} (+ c0) by least squares on the sequence; exact integer check."""
    def f(s):
        if not all(isinstance(x, int) for x in s):
            return None
        a = np.array(s, float)
        rows = [a[i - order:i][::-1] for i in range(order, len(a))]
        if len(rows) < order + const + 1:
            return None
        A = np.array(rows); y = a[order:]
        if const:
            A = np.c_[A, np.ones(len(A))]
        c, *_ = np.linalg.lstsq(A, y, rcond=None)
        if np.abs(A @ c - y).max() > 1e-6 * (1 + np.abs(y).max()):
            return None
        x = a[::-1][:order]
        v = float(x @ c[:order] + (c[order] if const else 0))
        return int(round(v)) if abs(v - round(v)) < 1e-6 * (1 + abs(v)) else None
    f.__name__ = f"linrec{order}{'c' if const else ''}"
    return f


def p_poly(deg):
    def f(s):
        if not all(isinstance(x, int) for x in s) or len(s) < deg + 2:
            return None
        n = np.arange(len(s), dtype=float)
        A = np.vander(n, deg + 1)
        c, *_ = np.linalg.lstsq(A, np.array(s, float), rcond=None)
        if np.abs(A @ c - np.array(s)).max() > 1e-6 * (1 + np.abs(s).max()):
            return None
        v = float(np.vander(np.array([len(s)], float), deg + 1) @ c)
        return int(round(v)) if abs(v - round(v)) < 1e-5 * (1 + abs(v)) else None
    f.__name__ = f"poly{deg}"
    return f


def p_interleave(k, inner):
    """k interleaved sequences, each continued by `inner`."""
    def f(s):
        n = len(s)
        sub = [s[i] for i in range(n) if i % k == n % k]
        if len(sub) < 3:
            return None
        return inner(sub)
    f.__name__ = f"interleave{k}[{inner.__name__}]"
    return f


def p_period():
    """Smallest period p that the whole sequence repeats with: exact copying with a fixed lag."""
    def f(s):
        n = len(s)
        for p in range(1, n // 2 + 1):
            if all(s[i] == s[i - p] for i in range(p, n)):
                return s[n - p]
        return None
    f.__name__ = "period"
    return f


KNOWN = {
    "squares": [i * i for i in range(60)], "cubes": [i ** 3 for i in range(40)], "triangular": [i * (i + 1) // 2 for i in range(60)],
    "primes": [p for p in range(2, 400) if all(p % q for q in range(2, int(p ** 0.5) + 1))],
    "powers2": [2 ** i for i in range(40)], "factorial": [1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880, 3628800],
    "fibonacci": [0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987, 1597, 2584, 4181],
}


def p_known():
    """Task recognition: the sequence is a contiguous window of a known named sequence."""
    def f(s):
        for name, K in KNOWN.items():
            n = len(s)
            for st in range(len(K) - n):
                if K[st:st + n] == list(s):
                    return K[st + n]
        return None
    f.__name__ = "known"
    return f


def default_predictors(induction=True, recognition=True, fitting=True, fuzzy=True, search=False):
    P = []
    if recognition:
        P += [p_known(), p_constant_step("diff"), p_constant_step("ratio"), p_constant_step("cyclic")]
    if induction:
        P += [p_period(), p_induction("id", 2), p_induction("id", 1)]
        if fuzzy:
            P += [p_induction("diff", 2), p_induction("ratio", 2), p_induction("cyclic", 2)]
    if fitting:
        P += [p_linrec(1), p_linrec(2, False), p_linrec(2), p_linrec(3), p_poly(2), p_poly(3),
              p_interleave(2, p_constant_step("diff")), p_interleave(2, p_linrec(1)), p_interleave(3, p_constant_step("diff")),
              p_interleave(2, p_period())]
    if search:
        P += [p_search(7)]
    return P


COST = {"known": 0.0, "const@diff": 0.0, "const@ratio": 0.0, "const@cyclic": 0.0, "period": 0.0, "induce@id": 0.02,
        "induce@diff": 0.03, "induce@ratio": 0.03, "induce@cyclic": 0.03, "linrec1": 0.03, "linrec2": 0.04, "linrec2c": 0.05,
        "linrec3c": 0.07, "poly2": 0.04, "poly3": 0.06}


def prequential(f, s, start):
    """Rolling check: predict s[t] from s[:t] for t = start..n-1. Returns (hits, trials)."""
    h = t = 0
    for i in range(start, len(s)):
        try:
            p = f(s[:i])
        except Exception:
            p = None
        if p is None:
            continue  # the predictor did not have enough data yet: not a test
        t += 1
        h += p == s[i]
    return h, t


def predict_next(seq, predictors=None, threshold=0.6, last=3, use_check=True):
    predictors = predictors or default_predictors()
    seq = list(seq)
    rows = []
    for f in predictors:
        try:
            p = f(seq)
        except Exception:
            p = None
        if p is None:
            continue
        if use_check:
            h, t = prequential(f, seq, max(2, len(seq) - last))
        else:
            h, t = 0, 0
        conf = (h + 1) / (t + 2)
        cost = COST.get(f.__name__, 0.06 if "interleave" in f.__name__ else 0.05)
        rows.append((conf - cost, f.__name__, p, conf, (h, t)))
    if not rows:
        return Result(refused=True)
    rows.sort(key=lambda r: r[0], reverse=True)
    b = rows[0]
    return Result(answer=b[2], confidence=b[3], method=b[1], kind="seq", refused=b[3] < threshold, loo=b[4],
                  ranking=[(r[1], round(r[3], 2), r[2]) for r in rows[:6]])


# ---------------------------------------------------------------- task learning by program search
_BIN = {
    "+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b,
    "//": lambda a, b: np.where(b != 0, np.floor_divide(a, np.where(b == 0, 1, b)), 10 ** 9),
    "%": lambda a, b: np.where(b != 0, np.mod(a, np.where(b == 0, 1, b)), 10 ** 9),
    "max": np.maximum, "min": np.minimum, "absdiff": lambda a, b: np.abs(a - b),
}
_COMM = {"+", "*", "max", "min", "absdiff"}


def search_program(s, max_size=7, ops=("+", "-", "*", "//", "%", "max", "min", "absdiff"), consts=(1, 2, 3, 4, 5, 10),
                   start=3, cap=30000):
    """Smallest expression F(a1, a2, a3, n, constants) with s[t] = F(s[t-1], s[t-2], s[t-3], t) for every t >= start.
    Bottom-up enumeration by size with observational-equivalence pruning (two expressions that give the same
    values on the data are the same hypothesis). Returns (expr_string, evaluator) or None."""
    if not all(isinstance(x, int) for x in s) or len(s) < start + 2:
        return None
    T = len(s)
    a = np.array(s, dtype=np.int64)
    ts = np.arange(start, T)
    target = a[start:]
    leaves = {"a1": a[ts - 1], "a2": a[ts - 2], "a3": a[ts - 3], "n": ts.astype(np.int64)}
    for c in consts:
        leaves[str(c)] = np.full(len(ts), c, np.int64)
    by_size = {1: []}
    seen = {}
    for name, v in leaves.items():
        k = v.tobytes()
        if k not in seen:
            seen[k] = name
            by_size[1].append((name, v))
            if np.array_equal(v, target) and name not in [str(c) for c in consts]:
                return name, _compile(name)
    for size in range(2, max_size + 1):
        cur = []
        for ls in range(1, size - 1):
            rs = size - 1 - ls
            if rs < 1:
                continue
            for op in ops:
                if op in _COMM and ls > rs:
                    continue
                f = _BIN[op]
                for ln, lv in by_size.get(ls, []):
                    for rn, rv in by_size.get(rs, []):
                        with np.errstate(all="ignore"):
                            v = f(lv, rv)
                        if np.abs(v).max() > 10 ** 12:
                            continue
                        k = v.tobytes()
                        if k in seen:
                            continue
                        e = f"{op}({ln},{rn})"
                        seen[k] = e
                        if np.array_equal(v, target):
                            return e, _compile(e)
                        cur.append((e, v))
                        if len(cur) > cap:
                            break
                    if len(cur) > cap:
                        break
        by_size[size] = cur
    return None


def _compile(e):
    import re
    def ev(s, t):
        env = {"a1": s[t - 1], "a2": s[t - 2], "a3": s[t - 3], "n": t}

        def rec(x):
            x = x.strip()
            if x in env:
                return env[x]
            if re.fullmatch(r"-?\d+", x):
                return int(x)
            op, rest = x.split("(", 1)
            rest = rest[:-1]
            depth = 0
            for i, ch in enumerate(rest):
                depth += ch == "("
                depth -= ch == ")"
                if ch == "," and depth == 0:
                    l, r = rec(rest[:i]), rec(rest[i + 1:])
                    break
            if op == "+": return l + r
            if op == "-": return l - r
            if op == "*": return l * r
            if op == "//": return l // r if r else None
            if op == "%": return l % r if r else None
            if op == "max": return max(l, r)
            if op == "min": return min(l, r)
            if op == "absdiff": return abs(l - r)
        return rec(e)
    return ev


def p_search(max_size=7, ops=("+", "-", "*", "//", "%", "max", "min", "absdiff")):
    def f(s):
        r = search_program(s, max_size, ops)
        if r is None:
            return None
        e, ev = r
        v = ev(list(s), len(s))
        return int(v) if v is not None else None
    f.__name__ = f"search{max_size}"
    return f


COST["search5"] = 0.08
COST["search7"] = 0.1
