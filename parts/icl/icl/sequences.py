"""Sequence continuation in context: induction copying over representations, known-family recognition and
per-sequence fitting, chosen by prequential (rolling leave-future-out) checks on the sequence itself.

A sequence is a list of ints or of strings. predict_next(seq) -> Result.
"""
from fractions import Fraction
from itertools import product
import math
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


def default_predictors(induction=True, recognition=True, fitting=True, fuzzy=True, search=False, extended=False):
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
    if extended:  # round 3: OEIS-style library and the wider search grammar (digit sum, reversal, alternation)
        P += [p_known_affine(), p_filtered_naturals(), p_interleave(2, p_known_affine())]
        if search:
            g = p_search(7, unary_ops=True, alt=True, consts=tuple(range(1, 11)))
            g.__name__ = "search7u"
            P += [g]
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


DEADLINE = [None]  # round 3: anytime; program search gives up past this time (set by predict_next)


def predict_next(seq, predictors=None, threshold=0.6, last=3, use_check=True, agree=False, budget_s=None):
    import time
    predictors = predictors or default_predictors()
    DEADLINE[0] = time.time() + budget_s if budget_s else None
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
    conf = b[3]
    if agree:
        # round 3: independent methods (different kinds of rule) that agree on the same next term add confidence
        fams = {r[1].split("[")[0].rstrip("0123456789cu") for r in rows if r[2] == b[2]}
        if len(fams) >= 2:
            conf = min(0.9, conf + 0.15 * (len(fams) - 1))
    return Result(answer=b[2], confidence=conf, method=b[1], kind="seq", refused=conf < threshold, loo=b[4],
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
                   start=3, cap=30000, unary_ops=False, alt=False):
    """Smallest expression F(a1, a2, a3, n, constants) with s[t] = F(s[t-1], s[t-2], s[t-3], t) for every t >= start.
    Bottom-up enumeration by size with observational-equivalence pruning (two expressions that give the same
    values on the data are the same hypothesis). Returns (expr_string, evaluator) or None."""
    if not all(isinstance(x, int) for x in s) or len(s) < start + 2:
        return None
    import time
    if DEADLINE[0] is not None and time.time() > DEADLINE[0]:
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
    def _ds(v):
        return np.array([sum(int(c) for c in str(abs(int(x)))) for x in v], np.int64)

    def _rev(v):
        return np.array([int(str(abs(int(x)))[::-1]) * (1 if x >= 0 else -1) for x in v], np.int64)
    unary = {"ds": _ds, "rev": _rev} if unary_ops else {}
    for size in range(2, max_size + 1):
        if DEADLINE[0] is not None and time.time() > DEADLINE[0]:
            return None
        cur = []
        for un, uf in unary.items():  # round 3: digit sum and digit reversal of a smaller expression
            for ln, lv in by_size.get(size - 1, []):
                if np.abs(lv).max() > 10 ** 12:
                    continue
                v = uf(lv)
                k = v.tobytes()
                if k in seen:
                    continue
                e = f"{un}({ln})"
                seen[k] = e
                if np.array_equal(v, target):
                    return e, _compile(e)
                cur.append((e, v))
        if alt and size >= 3:  # round 3: alt(X, Y) = X at even t, Y at odd t (alternating rules)
            par = (ts % 2 == 0)
            small = [(e, v) for sz in (1, 3) for e, v in by_size.get(sz, []) if "a1" in e or "a2" in e]
            n_alt = 0
            for ls in (1, 3):
                rs = size - 1 - ls
                if rs not in (1, 3):
                    continue
                L_ = [(e, v) for e, v in small if e.count("(") == (ls > 1)]
                R_ = [(e, v) for e, v in small if e.count("(") == (rs > 1)]
                for ln, lv in L_:
                    for rn, rv in R_:
                        n_alt += 1
                        if n_alt > 400000:
                            break
                        v = np.where(par, lv, rv)
                        if np.array_equal(v, target):
                            e = f"alt({ln},{rn})"
                            return e, _compile(e)
        for ls in range(1, size - 1):
                rs = size - 1 - ls
                for ln, lv in by_size.get(ls, []):
                    for rn, rv in by_size.get(rs, []):
                        v = np.where(par, lv, rv)
                        k = v.tobytes()
                        if k in seen:
                            continue
                        e = f"alt({ln},{rn})"
                        seen[k] = e
                        if np.array_equal(v, target):
                            return e, _compile(e)
                        cur.append((e, v))
                        if len(cur) > cap:
                            break
                    if len(cur) > cap:
                        break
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
                        if op == "*" and int(np.abs(lv).max()) * int(np.abs(rv).max()) > 4 * 10 ** 18:
                            continue  # round 7: would overflow int64
                        with np.errstate(all="ignore"):
                            v = f(lv, rv)
                        if np.abs(v).max() > 10 ** 17:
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
            if op in ("ds", "rev"):
                v = rec(rest)
                if v is None:
                    return None
                return sum(int(c) for c in str(abs(v))) if op == "ds" else int(str(abs(v))[::-1]) * (1 if v >= 0 else -1)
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
            if op == "alt": return l if t % 2 == 0 else r
        return rec(e)
    return ev


def p_search(max_size=7, ops=("+", "-", "*", "//", "%", "max", "min", "absdiff"), unary_ops=False, alt=False,
             consts=(1, 2, 3, 4, 5, 10)):
    def f(s):
        r = search_program(s, max_size, ops, consts=consts, unary_ops=unary_ops, alt=alt)
        if r is None:
            return None
        e, ev = r
        v = ev(list(s), len(s))
        return int(v) if v is not None else None
    f.__name__ = f"search{max_size}"
    return f


COST["search5"] = 0.08
COST["search7"] = 0.1


# ---------------------------------------------------------------- round 3: an OEIS-style library from a grammar
def _primes(k):
    out, c = [], 2
    while len(out) < k:
        if all(c % p for p in out if p * p <= c):
            out.append(c)
        c += 1
    return out


def build_library(n_terms=40):
    """Known sequences: classic closed forms plus every recurrence a_t = F(a_{t-1}, a_{t-2}, t) generated from a
    small grammar (F of size <= 5 over a1, a2, t, 1, 2, 3 with +, -, *) and a few initial values. Sequences are
    kept once (by their first 14 terms), cut where they pass 10^12, and dropped when short or constant.
    This plays the part OEIS plays for a person: a large table of sequences to recognise, generated, not typed."""
    import itertools as it
    lib = {}

    def add(name, seq):
        seq = [int(v) for v in seq if abs(int(v)) <= 10 ** 15]
        if len(seq) < 10 or len(set(seq[:10])) < 3:
            return
        key = tuple(seq[:14])
        if key not in lib:
            lib[key] = (name, seq)
    n = list(range(n_terms))
    P = _primes(n_terms + 5)
    fib = [0, 1]
    while len(fib) < n_terms:
        fib.append(fib[-1] + fib[-2])
    closed = {"n": n, "n^2": [i * i for i in n], "n^3": [i ** 3 for i in n], "2^n": [2 ** i for i in n], "3^n": [3 ** i for i in n],
              "n!": [math.factorial(i) for i in range(18)], "triangular": [i * (i + 1) // 2 for i in n],
              "pentagonal": [i * (3 * i - 1) // 2 for i in n], "primes": P, "fibonacci": fib,
              "catalan": [math.comb(2 * i, i) // (i + 1) for i in range(25)], "digitsum(n)": [sum(int(c) for c in str(i)) for i in n],
              "prime_gaps": [P[i + 1] - P[i] for i in range(n_terms)], "composites": [c for c in range(4, 200) if any(c % p == 0 for p in range(2, c))][:n_terms],
              "n*2^n": [i * 2 ** i for i in n], "2^n-1": [2 ** i - 1 for i in n], "squares_of_primes": [p * p for p in P],
              "lucas": [2, 1] + [0] * (n_terms - 2)}
    for i in range(2, n_terms):
        closed["lucas"][i] = closed["lucas"][i - 1] + closed["lucas"][i - 2]
    for k, v in closed.items():
        add(k, v)
    if globals().get("extra_library"):
        for k, v in extra_library(n_terms).items():
            v = [int(x) for x in v if abs(int(x)) <= 10 ** 15]
            lib.setdefault(tuple(v[:14]), (k, v))
    leaves = ["a1", "a2", "t", "1", "2", "3"]
    exprs = {1: leaves}
    for size in (3, 5):
        out = []
        for ls in range(1, size - 1, 2):
            rs = size - 1 - ls
            for op in "+-*":
                for l in exprs.get(ls, []):
                    for r in exprs.get(rs, []):
                        out.append(f"({l}{op}{r})")
        exprs[size] = out
    import re
    allx = [e for s_ in (1, 3, 5) for e in exprs[s_] if "a1" in e or "a2" in e]
    for e in allx:
        code = compile(e, "<g>", "eval")
        for init in ((0, 1), (1, 1), (1, 2), (2, 1), (1, 3), (2, 3)):
            seq = list(init)
            ok = True
            for t in range(2, n_terms):
                v = eval(code, {}, {"a1": seq[-1], "a2": seq[-2], "t": t})
                if abs(v) > 10 ** 15:
                    break
                seq.append(v)
            add(f"a_t={e}, a0,a1={init}", seq)
    return [v for v in lib.values()]


_LIB = None


def p_known_affine():
    """Recognise the sequence as an affine image a*K + b of a window of a library sequence K (round 3)."""
    def f(s):
        global _LIB
        if not all(isinstance(x, int) for x in s) or len(s) < 4:
            return None
        if _LIB is None:
            lib = build_library()
            L = max(len(q) for _, q in lib)
            M = np.full((len(lib), L), np.nan)
            for i, (_, q) in enumerate(lib):
                M[i, :len(q)] = q
            _LIB = (lib, M)
        lib, M = _LIB
        m = len(s)
        q = np.array(s, float)
        best = None
        for st in range(0, M.shape[1] - m):
            W = M[:, st:st + m + 1]
            w0, w1 = W[:, 0], W[:, 1]
            with np.errstate(all="ignore"):
                a = (q[1] - q[0]) / (w1 - w0)
                b = q[0] - a * w0
                fit = np.abs(a[:, None] * W[:, :m] + b[:, None] - q[None]).max(1)
            ok = np.where((fit < 1e-6) & np.isfinite(W[:, m]) & (a != 0) & np.isfinite(a))[0]
            for i in ok:
                v = a[i] * W[i, m] + b[i]
                if abs(v - round(v)) < 1e-6:
                    # prefer simple transforms (a = 1, b = 0) and classic sequences (listed first)
                    score = (abs(a[i]) != 1) + (b[i] != 0) + (i > 20) * 0.5
                    if best is None or score < best[0]:
                        best = (score, int(round(v)))
        return None if best is None else best[1]
    f.__name__ = "known_affine"
    return f


COST["known_affine"] = 0.03
COST["filtered_naturals"] = 0.04
COST["search7u"] = 0.1


# ---------------------------------------------------------------- round 7: general sequence mechanisms
def _is_prime(n):
    return n > 1 and all(n % p for p in range(2, int(n ** 0.5) + 1))


def _dsum(n):
    return sum(int(c) for c in str(abs(n)))


def predicate_grammar():
    """Predicates on naturals from a small grammar: residues, multiples of either of two numbers, digit sums,
    palindromes, primes and composites, digits from a restricted set (counting in base k written in decimal)."""
    P = {}
    for k in range(2, 13):
        P[f"x%{k}!=0"] = (lambda k: lambda x: x % k != 0)(k)
        for r in range(k):
            P[f"x%{k}=={r}"] = (lambda k, r: lambda x: x % k == r)(k, r)
    for a in range(2, 10):
        for b in range(a + 1, 11):
            P[f"x%{a}==0|x%{b}==0"] = (lambda a, b: lambda x: x % a == 0 or x % b == 0)(a, b)
    for k in range(1, 40):
        P[f"dsum=={k}"] = (lambda k: lambda x: _dsum(x) == k)(k)
    P["palindrome"] = lambda x: str(x) == str(x)[::-1]
    P["prime"] = _is_prime
    P["composite"] = lambda x: x > 3 and not _is_prime(x)
    for k in range(2, 10):
        P[f"digits<{k}"] = (lambda k: lambda x: all(int(c) < k for c in str(x)))(k)
    P["square"] = lambda x: int(x ** 0.5) ** 2 == x
    P["bin_palindrome"] = lambda x: bin(x)[2:] == bin(x)[2:][::-1]
    return P


_PREDS = None


def p_filtered_naturals():
    """The sequence lists, in order, the naturals that satisfy a predicate: every term satisfies it and every
    number strictly between two consecutive terms does not. Predict the next natural that satisfies it."""
    def f(s):
        global _PREDS
        if not all(isinstance(x, int) for x in s) or len(s) < 4 or any(b <= a for a, b in zip(s, s[1:])) or s[0] < 0:
            return None
        if s[-1] - s[0] > 20000:
            return None
        if _PREDS is None:
            _PREDS = predicate_grammar()
        best = None
        for name, p in _PREDS.items():
            try:
                if not all(p(x) for x in s):
                    continue
                if any(p(x) for a, b in zip(s, s[1:]) for x in range(a + 1, b)):
                    continue
            except Exception:
                continue
            gaps = set(b - a for a, b in zip(s, s[1:]))
            if len(gaps) == 1 and not name.startswith("x%"):
                continue  # arithmetic progressions are left to the simpler predictors
            x = s[-1] + 1
            while x < s[-1] + 20000 and not p(x):
                x += 1
            cand = (len(name), x)
            if best is None or cand < best:
                best = cand
        return None if best is None else best[1]
    f.__name__ = "filtered_naturals"
    return f


def _look_and_say(n):
    out, s = [], "1"
    for _ in range(n):
        out.append(int(s))
        s = "".join(str(len(list(g))) + k for k, g in __import__("itertools").groupby(s))
    return out


def extra_library(n_terms=40):
    """Round 7 additions to the generated sequence library: more closed forms of the index."""
    n = list(range(1, n_terms))
    lib = {"n^n": [i ** i for i in range(1, 16)], "reversed_n": [int(str(i)[::-1]) for i in n], "concat_1..n": [int("".join(map(str, range(1, i + 1)))) for i in range(1, 15)],
           "k_repeated_k": [k for k in range(1, 45) for _ in range(k)][:400], "ruler": [((i & -i).bit_length()) for i in n],
           "look_and_say": _look_and_say(12), "count_up_blocks": [j for k in range(1, 10) for j in range(k)],
           "sum_consecutive_primes": (lambda P: [P[i] + P[i + 1] for i in range(len(P) - 1)])(_primes(n_terms + 2)),
           "n*(n+1)*(n+2)": [i * (i + 1) * (i + 2) for i in n], "2^n+n": [2 ** i + i for i in n], "3^n+n": [3 ** i + i for i in n],
           "n^2+1": [i * i + 1 for i in n], "cumsum_primes": list(__import__("itertools").accumulate(_primes(n_terms))),
           "cumsum_squares": list(__import__("itertools").accumulate(i * i for i in n)),
           "cumsum_fib": list(__import__("itertools").accumulate((lambda f: [f.append(f[-1] + f[-2]) or f[-3] for _ in range(n_terms)])([1, 1]))), "binary_n": [int(bin(i)[2:]) for i in n], "digitsum_n": [_dsum(i) for i in n]}
    return lib
