"""Rule-based MATH solver: pattern handlers that dispatch to SymPy.

solve(question) -> (answer_latex or None, handler_name or None)

Each handler looks for one problem shape. If the shape does not match, or anything
is ambiguous, it returns None and the next handler is tried. If no handler
answers, the solver abstains.
"""
import itertools
import math
import re

import sympy as sp

from grade import time_limit
from latexmath import (ORDINALS, WORD_NUMS, extract_math, fmt, fmt_interval, is_const,
                       nice_const, to_eq, to_expr, word_number, clean_latex)

HANDLERS = []


def handler(fn):
    HANDLERS.append(fn)
    return fn


class Ctx:
    def __init__(self, q):
        self.q = q
        self.maths, plain = extract_math(q)
        plain = re.sub(r"\[asy\].*?\[/asy\]", " [asy] ", plain, flags=re.S)
        self.plain = re.sub(r"\s+", " ", plain).strip()
        self.low = self.plain.lower()
        # text with math inlined, for keyword checks
        self.flat = re.sub(r"\s+", " ", q)
        self.lflat = self.flat.lower()
        sents = re.split(r"(?<=[.?!])\s+", self.plain.strip())
        self.sents = [s for s in sents if s]
        self.has_asy = "[asy]" in q

    def m(self, k):
        return self.maths[k]

    def math_in(self, s):
        return [self.maths[int(k)] for k in re.findall(r"§(\d+)§", s)]


def solve(question, timeout=10, total=40):
    import time
    import latexmath
    ctx = Ctx(question)
    latexmath.LOG10 = bool(re.search(r"base[- ]?10 logarithm|base[- ]?\$?10\$? log|common logarithm", ctx.lflat.lower()))
    t0 = time.process_time()
    for h in HANDLERS:
        left = total - (time.process_time() - t0)
        if left <= 0.5:
            break
        try:
            with time_limit(min(timeout, left)):
                ans = h(ctx)
        except Exception:
            ans = None
        if ans is not None and ans != "":
            return ans, h.__name__
    return None, None


# ---------------------------------------------------------------------------
# helpers

EXPRESS_TAIL = re.compile(
    r"(?:(?:express|write|give|enter|round|leave|simplify|put|present|list) (?:your |the |all |each |both |it\b|them\b)?"
    r"(?:answer|result|solution|final|values|value|roots|it\b|them\b)|your answer|answer as|\(?do not use|\(?express)", re.I)


def question_core(ctx):
    """Plain text with trailing 'Express your answer...' sentences removed."""
    keep = [s for s in ctx.sents if not EXPRESS_TAIL.match(s.strip())]
    return " ".join(keep).strip()


def wants_decimal(ctx):
    return bool(re.search(r"as a decimal|decimal to the nearest|nearest (tenth|hundredth|thousandth|whole|integer)|terminating decimal", ctx.lflat))


def rounding(ctx):
    m = re.search(r"nearest (tenth|hundredth|thousandth|whole number|integer|cent|dollar|percent|ten-thousandth)", ctx.lflat)
    if not m:
        return None
    return {"tenth": 1, "hundredth": 2, "thousandth": 3, "ten-thousandth": 4, "whole number": 0,
            "integer": 0, "cent": 2, "dollar": 0, "percent": 0}[m.group(1)]


def finish(ctx, v):
    """Apply decimal/rounding instructions, then format."""
    v = sp.nsimplify(v) if isinstance(v, float) else v
    r = rounding(ctx)
    if r is not None and is_const(v) and v.is_real:
        x = sp.N(v, 30)
        q = sp.Float(round(float(x), r) if r else round(float(x)))
        return fmt(q) if r else str(int(q))
    if wants_decimal(ctx) and is_const(v) and v.is_Rational:
        return fmt(sp.Float(v, 20))
    if re.search(r"mixed number", ctx.lflat) and v.is_Rational and v.q != 1 and abs(v) > 1:
        whole = int(abs(v.p) // v.q)
        rem = sp.Rational(abs(v.p) - whole * v.q, v.q)
        return ("-" if v < 0 else "") + "%d\\frac{%d}{%d}" % (whole, rem.p, rem.q)
    return fmt(v)


def all_numbers(text):
    return [sp.Rational(x.replace(",", "")) for x in re.findall(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?", text)]


def single_math(ctx, s):
    ms = ctx.math_in(s)
    return ms[0] if len(ms) == 1 else None


# ---------------------------------------------------------------------------
# Number theory


@handler
def divisor_count(ctx):
    m = re.search(r"how many (?:positive )?(?:whole[- ]number |integer |even |odd )?(?:divisors|factors) (?:does|do|are there (?:of|for)|of) (?:§(\d+)§|(\d[\d,]*))", ctx.low)
    if not m:
        return None
    if re.search(r"how many (?:positive )?(even|odd)", ctx.low):
        return None
    n = to_expr(ctx.m(int(m.group(1)))) if m.group(1) else sp.Integer(m.group(2).replace(",", ""))
    n = sp.Integer(n)
    rest = ctx.low[m.end():]
    if re.search(r"\b(than|but|except|that|which|other)\b", rest[:60]):
        return None
    return str(sp.divisor_count(n))


@handler
def sum_of_divisors(ctx):
    m = re.search(r"sum of (?:all )?(?:the )?(?:positive )?(?:whole[- ]number |integer )?(?:divisors|factors) of (?:§(\d+)§|(\d+))\s*[?.]", ctx.low)
    if not m:
        return None
    n = sp.Integer(to_expr(ctx.m(int(m.group(1)))) if m.group(1) else int(m.group(2)))
    return str(sp.divisor_sigma(n))


def _ints_in(ctx, s):
    vals = []
    for k in re.findall(r"§(\d+)§|(\d[\d,]*)", s):
        if k[0]:
            for part in clean_latex(ctx.m(int(k[0]))).split(","):
                part = part.strip()
                if part:
                    vals.append(sp.Integer(to_expr(part)))
        elif k[1]:
            vals.append(sp.Integer(k[1].replace(",", "")))
    return vals


@handler
def gcd_lcm(ctx):
    low = question_core(ctx).lower()
    m = re.search(r"(greatest common (?:divisor|factor)|gcd|least common multiple|lcm)\s+of\s+(.*?)(?:[?]|\.\s|\.$|$)", low)
    if not m:
        return None
    lst = re.split(r" is | are ", m.group(2))[0]
    nums = _ints_in(ctx, lst)
    if len(nums) < 2 or re.search(r"[a-z]{3,}", re.sub(r"§\d+§|and", "", lst)):
        return None
    pre = low[:m.start()]
    if re.search(r"(sum|product|difference|increased|decreased|plus|minus|times|ratio)", low.replace(m.group(1), "")):
        g = sp.gcd(nums) if ("common d" in m.group(1) or "common f" in m.group(1) or m.group(1) == "gcd") else sp.lcm(nums)
        # handle "the result when X is increased by k"
        mm = re.search(r"increased by (\d+)", low)
        if mm and "result" in pre:
            return str(g + int(mm.group(1)))
        return None
    if re.search(r"common (?:divisor|factor)|gcd", m.group(1)):
        return str(sp.gcd(nums))
    return str(sp.lcm(nums))


@handler
def gcd_lcm_math(ctx):
    # "Find $\gcd(a, b)$" or "$\mathop{\text{lcm}}[a,b]$" fully numeric
    core = question_core(ctx)
    ms = ctx.math_in(core)
    if len(ms) != 1:
        return None
    s = clean_latex(ms[0])
    m = re.fullmatch(r"\\?(gcd|text\{gcd\}|text\{lcm\}|lcm)\s*[\(\[](.*)[\)\]]", s)
    if not m:
        return None
    nums = [sp.Integer(to_expr(x)) for x in m.group(2).split(",")]
    return str(sp.gcd(nums) if "gcd" in m.group(1) else sp.lcm(nums))


BASE_NUM = re.compile(r"(\{?[0-9A-Fa-f]+\}?)_\{?(\d+)\}?")


def _from_base(digits, b):
    digits = digits.strip("{}")
    return int(digits, b)


def _to_base(n, b):
    if n == 0:
        return "0"
    neg = n < 0
    n = abs(n)
    ds = []
    while n:
        ds.append("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"[n % b])
        n //= b
    return ("-" if neg else "") + "".join(reversed(ds))


def _target_base(ctx):
    m = re.search(r"(?:in|to) base[- ]?(?:§(\d+)§|(\d+)|(two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|sixteen))", ctx.low)
    if m:
        if m.group(1):
            return int(to_expr(ctx.m(int(m.group(1)))))
        if m.group(2):
            return int(m.group(2))
        return WORD_NUMS[m.group(3)]
    m = re.search(r"base (two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|sixteen|\d+) (?:equivalent|representation|expression)", ctx.low)
    if m:
        return word_number(m.group(1))
    return None


@handler
def base_arith(ctx):
    tb = _target_base(ctx)
    if tb is None or re.search(r"how many|digit|sum of|smallest|largest|greatest|least", ctx.low):
        return None
    # find a math segment with base-subscripted numbers
    for s in ctx.maths:
        cs = clean_latex(s)
        if not BASE_NUM.search(cs):
            continue
        expr_s = BASE_NUM.sub(lambda m: "(%d)" % _from_base(m.group(1), int(m.group(2))), cs)
        expr_s = expr_s.replace("\\cdot", "*").replace("\\div", "/").replace("\\times", "*")
        if re.search(r"[a-zA-Z\\]", expr_s):
            return None
        try:
            v = sp.sympify(expr_s)
        except Exception:
            return None
        if not v.is_Integer:
            return None
        if "sum" in ctx.low and "+" not in expr_s and len(ctx.maths) > 1:
            return None
        return "%s_{%d}" % (_to_base(int(v), tb), tb)
    # plain decimal number to convert: "Express 555_{10}" handled above; "What is 999 in base 6"
    m = re.search(r"(?:express|convert|write|what is)\s+(?:the (?:decimal |base 10 )?number\s+)?(?:§(\d+)§|(\d+))\s+(?:in|to) base", ctx.low)
    if m:
        n = int(to_expr(ctx.m(int(m.group(1))))) if m.group(1) else int(m.group(2))
        return "%s_{%d}" % (_to_base(n, tb), tb)
    return None


@handler
def base_to_decimal(ctx):
    if not re.search(r"base[- ]?(?:ten|10)\b|in base 10|decimal|base-10", ctx.low) or _target_base(ctx) not in (None, 10):
        return None
    if not re.search(r"(express|convert|what is|write|equal|number)", ctx.low):
        return None
    for s in ctx.maths:
        cs = clean_latex(s)
        if BASE_NUM.search(cs):
            expr_s = BASE_NUM.sub(lambda m: "(%d)" % _from_base(m.group(1), int(m.group(2))), cs)
            expr_s = expr_s.replace("\\cdot", "*").replace("\\div", "/")
            if re.search(r"[a-zA-Z\\]", expr_s):
                return None
            v = sp.sympify(expr_s)
            if v.is_Integer:
                return str(v)
    return None


def _mod_target(ctx):
    """Find modulus in 'divided by N' / 'modulo N' / '(mod N)'."""
    low = ctx.low
    m = re.search(r"(?:divided by|modulo|mod)\s+(?:§(\d+)§|(\d+))", low)
    if m:
        if m.group(1):
            return to_expr(ctx.m(int(m.group(1))))
        return sp.Integer(m.group(2))
    m = re.search(r"modulo (\d+) remainder|mod(?:ulo)? (\d+) residue", low)
    if m:
        return sp.Integer(m.group(1) or m.group(2))
    return None


@handler
def remainder_numeric(ctx):
    low = ctx.low
    if "remainder" not in low and "modulo" not in low and "congruent" not in low and "mod" not in low and "residue" not in low:
        return None
    if re.search(r"polynomial|divided by §\d+§", low) and any(re.search(r"[a-z]", clean_latex(s).replace("\\cdot", "").replace("\\pmod", "").replace("\\bmod", "").replace("\\text", "")) for s in ctx.maths[:1] if "x" in s):
        return None
    # pmod inside a single math segment: "n \equiv -11213141 \pmod{18}" or "17^{-1} \pmod{83}"
    for s in ctx.maths:
        cs = clean_latex(s)
        m = re.search(r"^(.*?)\\(?:pmod|bmod|mod)\s*\{?(\d+)\}?\s*\)?\s*\??$", cs)
        if m:
            left, n = m.group(1).strip(), int(m.group(2))
            left = left.rstrip("( ")
            mm = re.fullmatch(r"([a-z])\s*\\equiv\s*(.+)", left)
            if mm:
                if not re.search(r"(what integer|find|what is|value)", low) or "remainder when" in low:
                    return None
                if re.search(r"[a-z]", mm.group(2).replace("\\cdot", "")):
                    return None
                val = _eval_mod(mm.group(2), n)
                if val is None:
                    return None
                return str(val)
            if re.search(r"\\equiv", left):
                return None
            if re.search(r"[a-z]", left.replace("\\cdot", "").replace("\\frac", "").replace("\\binom", "")):
                return None
            val = _eval_mod(left, n)
            if val is None:
                return None
            return str(val)
    n = _mod_target(ctx)
    if n is None or not n.is_Integer:
        return None
    # numeric expression whose remainder is asked
    m = re.search(r"remainder (?:when|of|is obtained when)\s+(?:the (?:sum|product|number|expression)\s+)?(?:§(\d+)§|(\d[\d,]*))", low) or \
        re.search(r"(?:§(\d+)§|(\d[\d,]*))\s+(?:is )?(?:divided by|modulo|mod)", low) or \
        re.search(r"remainder of the following (?:sum|product|expression)\W+§(\d+)§()", low) or \
        re.search(r"if §(\d+)§()\s*is congruent to", low) or \
        re.search(r"(?:sum|product)\W+§(\d+)§()", low)
    if not m:
        return None
    if m.group(1):
        e = ctx.m(int(m.group(1)))
        if re.search(r"[a-z]", clean_latex(e).replace("\\cdot", "").replace("\\ldots", "").replace("\\frac", "").replace("\\binom", "")):
            return None
        val = _eval_mod(e, int(n))
    else:
        val = int(m.group(2).replace(",", "")) % int(n)
    if val is None:
        return None
    return str(val)


def _eval_mod(e, n):
    cs = clean_latex(e)
    if "\\ldots" in cs:
        v = _eval_series(cs)
        if v is None:
            return None
        return int(v) % n
    # modular inverse a^{-1}
    m = re.fullmatch(r"(\d+)\^\{?-1\}?", cs.strip())
    if m:
        try:
            return pow(int(m.group(1)), -1, n)
        except ValueError:
            return None
    # big powers: evaluate with pow mod where possible
    expr = to_expr(cs)
    if not expr.is_Integer:
        expr = sp.simplify(expr)
    if expr.is_Integer:
        return int(expr) % n
    if expr.is_Rational:
        try:
            return (expr.p * pow(expr.q, -1, n)) % n
        except ValueError:
            return None
    return None


def _eval_series(cs):
    """Evaluate 'a + b + c + \\ldots + z' style arithmetic patterns (including alternating)."""
    cs = cs.replace(" ", "")
    m = re.fullmatch(r"(.*?)[+\-]?\\ldots([+\-].*)", cs)
    if not m:
        return None
    head, tail = m.group(1), m.group(2)
    terms = re.findall(r"[+\-]?[^+\-]+", head)
    tail_terms = re.findall(r"[+\-]?[^+\-]+", tail)
    try:
        hv = [sp.sympify(t) for t in terms]
        tv = [sp.sympify(t) for t in tail_terms]
    except Exception:
        return None
    if len(hv) < 3 or len(tv) < 1:
        return None
    vals = [int(x) for x in hv]
    absv = [abs(x) for x in vals]
    d = absv[1] - absv[0]
    if any(absv[i + 1] - absv[i] != d for i in range(len(absv) - 1)) or d == 0:
        return None
    signs = [1 if x >= 0 else -1 for x in vals]
    period = None
    for p in (1, 2):
        if all(signs[i] == signs[i % p] for i in range(len(signs))):
            period = p
            break
    if period is None:
        return None
    last = abs(int(tv[-1]))
    if (last - absv[0]) % d:
        return None
    count = (last - absv[0]) // d + 1
    total = 0
    for k in range(count):
        total += signs[k % period] * (absv[0] + k * d)
    # check provided tail terms agree with pattern
    for j, t in enumerate(reversed(tv)):
        k = count - 1 - j
        if signs[k % period] * (absv[0] + k * d) != int(t):
            return None
    return total


@handler
def congruence_substitute(ctx):
    # "If n ≡ 2 (mod 7), find the remainder when (n+2)(n+4)(n+6) is divided by 7"
    for s in ctx.maths:
        cs = clean_latex(s)
        m = re.fullmatch(r"([a-z])\s*\\equiv\s*(-?\d+)\s*\\?\(?\\?(?:pmod|bmod|mod)\s*\{?(\d+)\}?\)?", cs)
        if m:
            var, r, n = m.group(1), int(m.group(2)), int(m.group(3))
            mm = re.search(r"remainder when §(\d+)§ is divided by (?:§(\d+)§|(\d+))", ctx.low)
            if not mm:
                return None
            n2 = int(to_expr(ctx.m(int(mm.group(2))))) if mm.group(2) else int(mm.group(3))
            if n2 != n:
                return None
            e = to_expr(ctx.m(int(mm.group(1))))
            if e.free_symbols != {sp.Symbol(var)}:
                return None
            if not sp.Poly(e, sp.Symbol(var)).is_polynomial if hasattr(sp.Poly(e, sp.Symbol(var)), "is_polynomial") else False:
                return None
            return str(int(e.subs(sp.Symbol(var), r)) % n)
    return None


@handler
def units_digit(ctx):
    m = re.search(r"(units|ones|last) digit (?:of|in)\s+(?:the (?:number|product|sum|value)\s+)?(?:§(\d+)§|(\d+))", ctx.low)
    if not m or re.search(r"base", ctx.low):
        return None
    if m.group(1) == "last" and "nonzero" in ctx.low:
        return None
    if m.group(2):
        cs = clean_latex(ctx.m(int(m.group(2))))
        if re.search(r"[a-z]", re.sub(r"\\(cdot|ldots|times|frac)", "", cs)):
            return None
        val = _eval_mod(cs, 10)
    else:
        val = int(m.group(3)) % 10
    return None if val is None else str(val)


@handler
def fraction_to_decimal(ctx):
    core = question_core(ctx).lower()
    if not re.search(r"(as a decimal|to a (?:terminating )?decimal|expressed as a decimal|decimal (?:representation|equivalent|form))", ctx.lflat):
        return None
    if re.search(r"(digit|how many|sum|place)", core):
        return None
    ms = ctx.math_in(core)
    if len(ms) != 1:
        return None
    e = to_expr(ms[0])
    if not e.is_Rational:
        e = sp.nsimplify(e)
    if not e.is_Rational:
        return None
    q = e.q
    while q % 2 == 0:
        q //= 2
    while q % 5 == 0:
        q //= 5
    if q != 1:
        if rounding(ctx) is not None:
            return finish(ctx, e)
        return None
    return fmt(sp.Float(e, 30))


@handler
def terminating_decimal_digits(ctx):
    m = re.search(r"sum of the digits in the (?:terminating )?decimal representation of the fraction §(\d+)§", ctx.low)
    if m:
        e = to_expr(ctx.m(int(m.group(1))))
        if not e.is_Rational:
            return None
        s = _term_decimal(e)
        return None if s is None else str(sum(int(c) for c in s if c.isdigit()))
    m = re.search(r"last nonzero digit to the right of the decimal point in the decimal expansion of §(\d+)§", ctx.low)
    if m:
        e = to_expr(ctx.m(int(m.group(1))))
        s = _term_decimal(e)
        if s is None or "." not in s:
            return None
        frac = s.split(".")[1].rstrip("0")
        return frac[-1] if frac else None
    m = re.search(r"how many digits repeat|repeating block|digits in the repeating", ctx.low)
    if m:
        es = [to_expr(x) for x in ctx.maths]
        es = [e for e in es if e.is_Rational and e.q != 1]
        if len(es) != 1:
            return None
        q = es[0].q
        while q % 2 == 0:
            q //= 2
        while q % 5 == 0:
            q //= 5
        if q == 1:
            return None
        return str(sp.n_order(10, q))
    return None


def _term_decimal(e):
    q = e.q
    k = 0
    while q % 2 == 0:
        q //= 2
        k += 1
    j = 0
    while q % 5 == 0:
        q //= 5
        j += 1
    if q != 1:
        return None
    digits = max(k, j)
    v = e * 10 ** digits
    s = str(int(v))
    if digits:
        s = s.rjust(digits + 1, "0")
        s = s[:-digits] + "." + s[-digits:]
    return s


@handler
def count_divisible(ctx):
    # "How many of the first one hundred positive integers are divisible by 3, 4, and 5?"
    m = re.search(r"how many of the first ([a-z\- ]+|\d+) positive integers are (?:divisible by|multiples of) (.*?)\?", ctx.low)
    if m:
        n = word_number(m.group(1).replace(" hundred", "00").replace("one00", "100")) if not m.group(1).isdigit() else int(m.group(1))
        if n is None:
            n = {"one hundred": 100, "hundred": 100, "thousand": 1000, "one thousand": 1000}.get(m.group(1))
        if n is None:
            return None
        divs = _ints_in(ctx, m.group(2))
        if not divs or " or " in m.group(2):
            return None
        L = sp.lcm(divs)
        return str(n // int(L))
    m = re.search(r"how many (?:positive )?(?:integers|whole numbers|numbers) (?:between|from) (?:§(\d+)§|(\d+)) (?:and|to) (?:§(\d+)§|(\d+))(?:,? inclusive,?)? are (?:divisible by|multiples of) (?:§(\d+)§|(\d+))\??$", question_core(ctx).lower())
    if m:
        lo = int(to_expr(ctx.m(int(m.group(1))))) if m.group(1) else int(m.group(2))
        hi = int(to_expr(ctx.m(int(m.group(3))))) if m.group(3) else int(m.group(4))
        d = int(to_expr(ctx.m(int(m.group(5))))) if m.group(5) else int(m.group(6))
        if "inclusive" not in ctx.low and "from" not in ctx.low:
            return None
        return str(sum(1 for x in range(lo, hi + 1) if x % d == 0))
    return None


# ---------------------------------------------------------------------------
# Arithmetic sums of multiples, sequences


@handler
def sum_of_multiples(ctx):
    m = re.search(r"sum of all (?:of )?the (?:positive )?multiples of (\d+) between (\d+) and (\d+)", ctx.low)
    if m:
        k, a, b = map(int, m.groups())
        return str(sum(x for x in range(a + 1, b) if x % k == 0))
    return None


def _seq_terms(ctx):
    for s in ctx.maths:
        cs = clean_latex(s)
        if "\\ldots" in cs or re.search(r",\s*$", cs):
            parts = [p.strip() for p in cs.replace("\\{", "").replace("\\}", "").split(",")]
            parts = [p for p in parts if p and p != "\\ldots"]
            try:
                vals = [to_expr(p) for p in parts]
            except Exception:
                continue
            if len(vals) >= 3 and all(is_const(v) for v in vals):
                return vals
    m = re.search(r"sequence(?: of [a-z ]+)? ((?:-?\d+,\s*){2,}-?\d+),?\s*(?:§\d+§|\.\.\.)", ctx.low)
    if m:
        return [sp.Integer(x) for x in re.findall(r"-?\d+", m.group(1))]
    return None


@handler
def sequence_nth_term(ctx):
    if not re.search(r"(arithmetic|geometric)? ?(sequence|progression)", ctx.low):
        return None
    m = re.search(r"(?:what is|find|compute|determine) the (\w+)(?:-| )?(?:th|st|nd|rd)? term", ctx.lflat.lower()) or \
        re.search(r"the (\d+)(?:th|st|nd|rd) term", ctx.lflat.lower())
    if not m:
        return None
    w = m.group(1)
    n = ORDINALS.get(w) or (int(w) if w.isdigit() else None)
    if n is None:
        mm = re.search(r"\$(\d+)\^\{?\\text\{(?:th|st|nd|rd)\}\}?\$|(\d+)(?:th|st|nd|rd)", ctx.lflat)
        if not mm:
            return None
        n = int(mm.group(1) or mm.group(2))
    vals = _seq_terms(ctx)
    if not vals:
        return None
    d = [sp.simplify(vals[i + 1] - vals[i]) for i in range(len(vals) - 1)]
    if all(x == d[0] for x in d) and "geometric" not in ctx.low:
        return finish(ctx, sp.simplify(vals[0] + (n - 1) * d[0]))
    if all(v != 0 for v in vals):
        r = [sp.simplify(vals[i + 1] / vals[i]) for i in range(len(vals) - 1)]
        if all(x == r[0] for x in r) and "arithmetic" not in ctx.low:
            return finish(ctx, sp.simplify(vals[0] * r[0] ** (n - 1)))
    return None


# ---------------------------------------------------------------------------
# Counting


@handler
def choose_words(ctx):
    low = question_core(ctx).lower()
    pats = [
        r"(?:in )?how many (?:different )?ways (?:can|are there to|could) (?:we |you |i |he |she |they )?(?:choose|select|pick) (\w+) (?:[a-z\- ]+ )?(?:from|out of) (?:a (?:group|set|class|club|team) of )?(\w+)",
        r"how many ways (?:can|are there to) (\w+) [a-z ]+ be (?:chosen|selected|picked) from (?:a (?:group|set|class|club|team) of )?(\w+)",
        r"in how many ways can (\w+) [a-z ]+ be (?:chosen|selected|picked) from (?:a (?:group|set|class|club|team) of )?(\w+)",
    ]
    for p in pats:
        m = re.search(p, low)
        if m:
            k, n = word_number(m.group(1)), word_number(m.group(2))
            if k is None or n is None or k > n:
                return None
            if re.search(r"(order|matters|president|captain|arrange|line|row|if|but|must|at least|at most|exactly|includ|different roles|distinct roles|officer)", low[m.end():] + low[:m.start()]):
                return None
            return str(math.comb(n, k))
    m = re.search(r"with (\w+) different toppings\W+(?:he|she|they|you) (?:has|have) (\w+) different toppings to choose from\W+how many different pizzas", low)
    if m:
        k, n = word_number(m.group(1)), word_number(m.group(2))
        if k is None or n is None:
            return None
        return str(math.comb(n, k))
    return None


@handler
def outfits(ctx):
    low = question_core(ctx).lower()
    m = re.search(r"(?:you|i|he|she|they) (?:have|has) (.*?)\.\s*how many (?:different )?(outfits|combinations|meals|sandwiches|choices)[^?]*consisting of one (.*?)\?", low)
    if not m:
        return None
    items = re.findall(r"(\w+) (?:pairs of |different )?([a-z]+)", m.group(1))
    nums = [word_number(a) for a, b in items if word_number(a) is not None]
    if len(nums) < 2:
        return None
    return str(math.prod(nums))


@handler
def word_arrangements(ctx):
    m = re.search(r"(?:arrange|arrangements of|ways to arrange|ordering of|permutations of) (?:the letters of )?(?:the word )?(?:§(\d+)§|([A-Z]{2,}))", ctx.plain)
    if not m:
        return None
    if re.search(r"(?:if|such that|so that|where|without|begin|end|next to|adjacent|vowel|consonant|distinct letters? together)", ctx.low[m.end():]):
        return None
    w = ctx.m(int(m.group(1))) if m.group(1) else m.group(2)
    w = re.sub(r"\\text\{([^}]*)\}", r"\1", w)
    w = re.sub(r"[^A-Za-z]", "", w)
    if len(w) < 2:
        return None
    from collections import Counter
    c = Counter(w.upper())
    v = math.factorial(len(w))
    for k in c.values():
        v //= math.factorial(k)
    return str(v)


# ---------------------------------------------------------------------------
# Probability with explicit sample spaces

def _prime(n):
    return n > 1 and sp.isprime(n)


COND_WORDS = [
    (r"(?:a )?multiple of (\d+)", lambda m: (lambda x: x % int(m.group(1)) == 0)),
    (r"divisible by (\d+)", lambda m: (lambda x: x % int(m.group(1)) == 0)),
    (r"(?:an )?even(?: number)?", lambda m: (lambda x: x % 2 == 0)),
    (r"(?:an )?odd(?: number)?", lambda m: (lambda x: x % 2 == 1)),
    (r"(?:a )?prime(?: number)?", lambda m: (lambda x: _prime(x))),
    (r"(?:a )?perfect square", lambda m: (lambda x: x >= 0 and int(math.isqrt(x)) ** 2 == x)),
    (r"(?:a )?perfect cube", lambda m: (lambda x: round(abs(x) ** (1 / 3)) ** 3 == abs(x))),
    (r"(?:greater|more) than (\d+)", lambda m: (lambda x: x > int(m.group(1)))),
    (r"less than (\d+)", lambda m: (lambda x: x < int(m.group(1)))),
    (r"at least (\d+)", lambda m: (lambda x: x >= int(m.group(1)))),
    (r"at most (\d+)", lambda m: (lambda x: x <= int(m.group(1)))),
    (r"(?:equal to |exactly )?(\d+)", lambda m: (lambda x: x == int(m.group(1)))),
]


def parse_condition(text):
    text = text.strip().rstrip("?. ")
    neg = False
    if text.startswith("not "):
        neg, text = True, text[4:]
    for pat, mk in COND_WORDS:
        m = re.fullmatch(pat, text)
        if m:
            f = mk(m)
            return (lambda x, f=f: not f(x)) if neg else f
    return None


@handler
def dice_probability(ctx):
    low = question_core(ctx).lower()
    m = re.search(r"(two|three|2|3) (?:fair,? )?(?:standard )?(\d+|six|eight|four|twelve|twenty)?[- ]?(?:sided )?dice are (?:rolled|thrown|tossed)", low)
    if not m:
        return None
    k = word_number(m.group(1))
    sides = word_number(m.group(2)) if m.group(2) else 6
    mm = re.search(r"probability that the (sum|product) (?:of the (?:two |three )?(?:numbers|rolls|values)(?: shown| rolled)? )?is (.*?)\?", low)
    if not mm:
        return None
    cond = parse_condition(mm.group(2))
    if cond is None:
        return None
    tot = good = 0
    for roll in itertools.product(range(1, sides + 1), repeat=k):
        v = sum(roll) if mm.group(1) == "sum" else math.prod(roll)
        tot += 1
        good += bool(cond(v))
    return fmt(sp.Rational(good, tot))


@handler
def random_number_probability(ctx):
    low = question_core(ctx).lower()
    m = re.search(r"(?:a|an) (?:integer|number|whole number) (?:is )?(?:selected|chosen|picked) (?:at random|randomly) from (?:the (?:integers|numbers) )?(?:§(\d+)§|(\d+)) (?:through|to) (?:§(\d+)§|(\d+)),? inclusive\W+what is the probability that the number (?:is|will be) (.*?)\?", low)
    if not m:
        return None
    lo = int(to_expr(ctx.m(int(m.group(1))))) if m.group(1) else int(m.group(2))
    hi = int(to_expr(ctx.m(int(m.group(3))))) if m.group(3) else int(m.group(4))
    cond = parse_condition(m.group(5))
    if cond is None:
        return None
    xs = range(lo, hi + 1)
    return fmt(sp.Rational(sum(1 for x in xs if cond(x)), len(xs)))


# ---------------------------------------------------------------------------
# Vectors and matrices


def _matrix(s):
    cs = clean_latex(s)
    m = re.search(r"\\begin\{[pbv]?matrix\}(.*?)\\end\{[pbv]?matrix\}", cs, re.S)
    if not m:
        return None
    rows = [r for r in m.group(1).split("\\\\") if r.strip()]
    return sp.Matrix([[to_expr(c) for c in r.split("&")] for r in rows])


def _all_matrices(s):
    cs = clean_latex(s)
    out = []
    for m in re.finditer(r"\\begin\{([pbv]?matrix)\}(.*?)\\end\{\1\}", cs, re.S):
        rows = [r for r in m.group(2).split("\\\\") if r.strip()]
        out.append(sp.Matrix([[to_expr(c) for c in r.split("&")] for r in rows]))
    return out


def fmt_matrix(M):
    rows = [" & ".join(fmt(x) for x in M.row(i)) for i in range(M.rows)]
    return "\\begin{pmatrix} " + " \\\\ ".join(rows) + " \\end{pmatrix}"


@handler
def dot_cross(ctx):
    low = ctx.low
    mats = []
    for s in ctx.maths:
        mats += _all_matrices(s)
    if re.search(r"dot product of", low) and len(mats) == 2 and len(ctx.maths) <= 3:
        a, b = mats
        if a.shape != b.shape or 1 not in a.shape:
            return None
        return fmt(sp.simplify(a.dot(b)))
    if re.search(r"cross product of", low) and len(mats) == 2:
        a, b = mats
        if a.shape != (3, 1) or b.shape != (3, 1):
            return None
        return fmt_matrix(a.cross(b))
    return None


@handler
def matrix_expression(ctx):
    """Compute an expression of explicitly given matrices: A^27 + A^31, det, inverse."""
    defs = {}
    for s in ctx.maths:
        cs = clean_latex(s)
        for m in re.finditer(r"([A-Z])\s*=\s*(\\begin\{([pbv]?matrix)\}.*?\\end\{\3\})", cs, re.S):
            defs[m.group(1)] = _matrix(m.group(2))
    low = ctx.low
    if not defs:
        # determinant of an explicit matrix
        if re.search(r"(compute|evaluate|find)\b", low) and len(ctx.maths) >= 1:
            for s in ctx.maths:
                cs = clean_latex(s)
                m = re.fullmatch(r"\\begin\{vmatrix\}(.*?)\\end\{vmatrix\}", cs, re.S)
                if m:
                    M = _matrix(cs.replace("vmatrix", "pmatrix"))
                    if M.free_symbols:
                        return None
                    return fmt(sp.simplify(M.det()))
        return None
    m = re.search(r"(?:compute|find|evaluate|what is)\s+§(\d+)§", low)
    if not m:
        if re.search(r"(?:find|compute) the inverse of the matrix", low) or "inverse" in low:
            Ms = list(defs.values())
            if len(Ms) == 1 and "inverse" in low:
                M = Ms[0]
                if M.det() == 0:
                    return "\\begin{pmatrix} 0 & 0 \\\\ 0 & 0 \\end{pmatrix}" if "zero matrix" in low else None
                return fmt_matrix(M.inv())
        if re.search(r"determinant", low) and len(defs) == 1 and len(ctx.maths) <= 2:
            M = list(defs.values())[0]
            if M.free_symbols:
                return None
            return fmt(M.det())
        return None
    target = clean_latex(ctx.m(int(m.group(1))))
    if "\\det" in target and len(target) < 20:
        name = re.search(r"([A-Z])", target).group(1)
        M = defs.get(name)
        if M is None:
            return None
        return fmt(M.det())
    expr_s = target
    names = set(re.findall(r"(?<![a-zA-Z\\])([A-Z])(?![a-zA-Z])", expr_s))
    if not names or not names <= set(defs):
        return None
    for n in names:
        expr_s = re.sub(r"(?<![a-zA-Z\\])%s(?![a-zA-Z])" % n, "MAT" + n, expr_s)
    expr_s = expr_s.replace("^{-1}", "**(-1)").replace("^", "**").replace("{", "(").replace("}", ")").replace("\\cdot", "*")
    try:
        e = sp.sympify(expr_s, locals={("MAT" + n): sp.ImmutableMatrix(defs[n]) for n in names})
        e = sp.Matrix(e.doit()) if hasattr(e, "doit") else e
    except Exception:
        return None
    if isinstance(e, sp.MatrixBase):
        return fmt_matrix(sp.simplify(e))
    return None


# ---------------------------------------------------------------------------
# Coordinates


def _points(ctx, text=None):
    pts = []
    src = ctx.maths if text is None else ctx.math_in(text)
    for s in src:
        cs = clean_latex(s)
        for m in re.finditer(r"\(\s*(-?[^,()]+(?:\([^()]*\))?[^,()]*)\s*,\s*(-?[^,()]+(?:\([^()]*\))?[^,()]*)\s*(?:,\s*(-?[^,()]+))?\)", cs):
            try:
                p = tuple(to_expr(g) for g in m.groups() if g is not None)
            except Exception:
                continue
            if all(is_const(x) for x in p):
                pts.append(p)
    return pts


@handler
def distance_points(ctx):
    low = question_core(ctx).lower()
    if not re.search(r"(distance|length of the segment|how far)", low):
        return None
    m = re.search(r"(?:distance|length of the segment)[a-z ,]*between (?:the points )?§(\d+)§ and §(\d+)§", low) or \
        re.search(r"segment with endpoints (?:at )?§(\d+)§ and §(\d+)§", low)
    if not m:
        return None
    if re.search(r"\b(line|plane|circle|origin|parabola|graph|curve)\b", low):
        return None
    p = _points(ctx, "§%s§ §%s§" % (m.group(1), m.group(2)))
    if len(p) != 2 or len(p[0]) != len(p[1]):
        return None
    d = sp.sqrt(sum((a - b) ** 2 for a, b in zip(*p)))
    return finish(ctx, sp.simplify(d))


@handler
def midpoint(ctx):
    low = question_core(ctx).lower()
    m = re.search(r"midpoint of the (?:line )?segment (?:with endpoints|between|joining|whose endpoints are) (?:at )?§(\d+)§ and §(\d+)§", low)
    if not m or re.search(r"(sum|product) of the coordinates", low):
        p = _points(ctx) if m else None
        if m and p and len(p) == 2 and re.search(r"sum of the coordinates", low):
            return fmt(sp.simplify(sum((a + b) / 2 for a, b in zip(*p))))
        return None
    p = _points(ctx, "§%s§ §%s§" % (m.group(1), m.group(2)))
    if len(p) != 2:
        return None
    mid = [sp.simplify((a + b) / 2) for a, b in zip(*p)]
    return "(" + ", ".join(fmt(x) for x in mid) + ")"


@handler
def coordinate_conversion(ctx):
    low = ctx.low
    m = re.search(r"convert the point §(\d+)§ in (rectangular|polar|spherical|cylindrical) coordinates to (rectangular|polar|spherical|cylindrical) coordinates", low)
    if not m:
        return None
    src, dst = m.group(2), m.group(3)
    s = clean_latex(ctx.m(int(m.group(1))))
    inner = s.strip()
    if not (inner.startswith("(") and inner.endswith(")")):
        return None
    from grade import _split_top
    parts = [to_expr(p) for p in _split_top(inner[1:-1])]
    if src == "rectangular" and dst == "polar" and len(parts) == 2:
        x, y = parts
        r = sp.sqrt(x ** 2 + y ** 2)
        th = sp.atan2(y, x)
        if th < 0:
            th += 2 * sp.pi
        return "(%s, %s)" % (fmt(sp.simplify(r)), fmt(sp.simplify(th)))
    if src == "polar" and dst == "rectangular" and len(parts) == 2:
        r, th = parts
        return "(%s, %s)" % (fmt(sp.simplify(r * sp.cos(th))), fmt(sp.simplify(r * sp.sin(th))))
    if src == "spherical" and dst == "rectangular" and len(parts) == 3:
        rho, th, ph = parts
        v = [rho * sp.sin(ph) * sp.cos(th), rho * sp.sin(ph) * sp.sin(th), rho * sp.cos(ph)]
        return "(" + ", ".join(fmt(sp.simplify(x)) for x in v) + ")"
    if src == "cylindrical" and dst == "rectangular" and len(parts) == 3:
        r, th, z = parts
        v = [r * sp.cos(th), r * sp.sin(th), z]
        return "(" + ", ".join(fmt(sp.simplify(x)) for x in v) + ")"
    if src == "rectangular" and dst == "spherical" and len(parts) == 3:
        x, y, z = parts
        rho = sp.sqrt(x ** 2 + y ** 2 + z ** 2)
        th = sp.atan2(y, x)
        if th < 0:
            th += 2 * sp.pi
        ph = sp.acos(z / rho)
        return "(" + ", ".join(fmt(sp.simplify(v)) for v in (rho, th, ph)) + ")"
    if src == "rectangular" and dst == "cylindrical" and len(parts) == 3:
        x, y, z = parts
        r = sp.sqrt(x ** 2 + y ** 2)
        th = sp.atan2(y, x)
        if th < 0:
            th += 2 * sp.pi
        return "(" + ", ".join(fmt(sp.simplify(v)) for v in (r, th, z)) + ")"
    return None


# ---------------------------------------------------------------------------
# Polynomials


def _poly_var(e):
    fs = sorted(e.free_symbols, key=str)
    return fs[0] if len(fs) == 1 else None


@handler
def poly_division(ctx):
    low = ctx.low
    m = re.search(r"(quotient|remainder) when §(\d+)§ is divided by §(\d+)§", low)
    if not m:
        return None
    p = to_expr(ctx.m(int(m.group(2))))
    d = to_expr(ctx.m(int(m.group(3))))
    x = _poly_var(p + d)
    if x is None:
        return None
    if m.group(1) == "remainder" and sp.Poly(d, x).degree() == 1:
        root = sp.solve(d, x)[0]
        return fmt(sp.expand(p.subs(x, root)))
    q, r = sp.div(sp.Poly(p, x), sp.Poly(d, x))
    return fmt((q if m.group(1) == "quotient" else r).as_expr())


@handler
def poly_expand(ctx):
    core = question_core(ctx)
    low = re.sub(r",? and (?:express|write) (?:your answer|the result|it) in the form .*$", ".", core.lower())
    m = re.match(r"\s*(?:expand|simplify|multiply|expand and simplify|simplify and expand)(?: the (?:following )?(?:expression|product))?\s*(?:§(\d+)§)\s*[.?:]?\s*$", low)
    if not m:
        return None
    e = to_expr(ctx.m(int(m.group(1))))
    if is_const(e) or "=" in ctx.m(int(m.group(1))):
        return None
    if len(e.free_symbols) > 3:
        return None
    if low.startswith(" expand") or low.startswith("expand"):
        return fmt(sp.expand(e))
    r = sp.simplify(e)
    if r.is_polynomial() or r.is_rational_function():
        num, den = sp.fraction(sp.together(r))
        r = sp.expand(num) / sp.expand(den) if den != 1 else sp.expand(num)
    return fmt(r)


@handler
def poly_factor(ctx):
    core = question_core(ctx)
    m = re.match(r"\s*(?:completely )?factor(?: completely| the expression| the following expression)?(?: over the integers)?\s*[:]?\s*§(\d+)§\s*[.?]?\s*$", core.lower())
    if not m:
        return None
    e = to_expr(ctx.m(int(m.group(1))))
    if is_const(e):
        return None
    return fmt(sp.factor(e))


@handler
def constant_term(ctx):
    low = ctx.low
    m = re.search(r"(constant term|coefficient of §(\d+)§) in the (?:expansion|product|polynomial) (?:of )?§(\d+)§", low)
    if not m:
        return None
    e = to_expr(ctx.m(int(m.group(3))))
    ex = sp.expand(e)
    if m.group(1) == "constant term":
        x = _poly_var(e)
        if x is None:
            return None
        terms = sp.Add.make_args(ex)
        c = sum(t for t in terms if not t.has(x))
        return fmt(c)
    mono = to_expr(ctx.m(int(m.group(2))))
    coeff = sp.Poly(ex, *sorted(ex.free_symbols, key=str)).coeff_monomial(mono)
    return fmt(coeff)


@handler
def vieta(ctx):
    low = ctx.low
    m = re.search(r"(sum|product) of (?:all )?(?:of )?the (?:complex )?(roots|zeros|solutions)(?: of (?:the (?:polynomial|equation) )?(§(\d+)§|[a-z]))?", low)
    if not m:
        return None
    if re.search(r"(real|positive|negative|integer|distinct|squares|reciprocals|cubes)\s+(roots|solutions|zeros)", low) or "squares of" in low:
        return None
    # find the polynomial: the referenced math segment, or the only equation/polynomial
    cands = []
    if m.group(4):
        cands = [ctx.m(int(m.group(4)))]
    else:
        cands = [s for s in ctx.maths if re.search(r"[a-z]\^", s)]
    if len(cands) != 1:
        return None
    s = cands[0]
    defs = _func_defs(ctx)
    name = clean_latex(s).rstrip(". ")
    name = name[0] if re.fullmatch(r"[a-zA-Z](\([a-z]\))?", name) else name
    if name in defs:
        x = defs[name][0]
        e = _apply_defs(defs[name][1], defs)
        if any(isinstance(t, sp.core.function.AppliedUndef) for t in sp.preorder_traversal(e)):
            return None
    elif m.group(3) and len(m.group(3)) == 1 and m.group(3) in defs:
        return None
    else:
        cs = clean_latex(s)
        if cs.count("=") == 1:
            l, r = cs.split("=")
            if re.fullmatch(r"\s*[a-z]\([a-z]\)\s*", l):
                e = to_expr(r)
            else:
                e = to_expr(l) - to_expr(r)
        elif "=" in cs:
            return None
        else:
            e = to_expr(cs)
        x = _poly_var(e)
    if x is None:
        return None
    e = sp.together(e)
    num, den = sp.fraction(e)
    P = sp.Poly(sp.expand(num), x)
    if den.has(x):
        # roots of numerator that are not roots of denominator
        rts = sp.roots(P, multiple=True)
        if len(rts) != P.degree():
            return None
        rts = [r for r in rts if sp.simplify(den.subs(x, r)) != 0]
        return fmt(sp.simplify(sum(rts) if m.group(1) == "sum" else sp.prod(rts)))
    n = P.degree()
    if n < 1:
        return None
    c = P.all_coeffs()
    if m.group(1) == "sum":
        return fmt(sp.Rational(-1) * c[1] / c[0] if n >= 1 else None)
    return fmt((-1) ** n * c[-1] / c[0])


# ---------------------------------------------------------------------------
# Function definitions and evaluation


def _func_defs(ctx):
    """Collect definitions like f(x) = ... (including piecewise)."""
    defs = {}
    for s in ctx.maths:
        cs = clean_latex(s)
        for part in re.split(r"(?<=[^\\]),\s*(?=[a-zA-Z]\s*\()|\\quad|;|\s+and\s+", cs):
            m = re.match(r"\s*([a-zA-Z])\s*\(\s*([a-z])\s*\)\s*=\s*(.+)$", part, re.S)
            if not m:
                continue
            name, var, body = m.groups()
            body = body.strip().rstrip(".,")
            x = sp.Symbol(var)
            pw = _piecewise(body, x)
            if pw is not None:
                defs[name] = (x, pw)
                continue
            if "\\begin" in body or "=" in body:
                continue
            try:
                e = to_expr(body)
            except Exception:
                continue
            defs[name] = (x, e)
    return defs


def _piecewise(body, x):
    m = re.search(r"\\begin\{(?:cases|array)\}(?:\{[a-z]*\})?(.*?)\\end\{(?:cases|array)\}", body, re.S)
    if not m:
        return None
    pieces = []
    for row in m.group(1).split("\\\\"):
        if not row.strip():
            continue
        if "&" not in row:
            return None
        ex, cond = row.split("&", 1)
        cond = re.sub(r"\\text\{\s*(if|for|when)\s*\}", "", cond)
        cond = re.sub(r"\\text\{[^}]*\}", "", cond).strip().rstrip(".,")
        cond = re.sub(r"^(if|for|when)\s+", "", cond.strip())
        e = to_expr(ex)
        if not cond or cond in ("otherwise",):
            c = True
        else:
            c = _parse_cond(cond, x)
            if c is None:
                return None
        pieces.append((e, c))
    if not pieces:
        return None
    return sp.Piecewise(*pieces)


def _parse_cond(cond, x):
    cond = cond.replace("\\leq", "<=").replace("\\geq", ">=").replace("\\le", "<=").replace("\\ge", ">=").replace("\\lt", "<").replace("\\gt", ">")
    parts = re.split(r"(<=|>=|<|>)", cond)
    if len(parts) == 3:
        a, op, b = parts
        A, B = to_expr(a), to_expr(b)
        return {"<": sp.Lt, ">": sp.Gt, "<=": sp.Le, ">=": sp.Ge}[op](A, B)
    if len(parts) == 5:
        a, op1, b, op2, c = parts
        A, B, C = to_expr(a), to_expr(b), to_expr(c)
        f = {"<": sp.Lt, ">": sp.Gt, "<=": sp.Le, ">=": sp.Ge}
        return sp.And(f[op1](A, B), f[op2](B, C))
    return None


def _apply_defs(e, defs):
    for _ in range(12):
        changed = False
        for name, (x, body) in defs.items():
            F = sp.Function(name)
            new = e.replace(lambda t: isinstance(t, sp.core.function.AppliedUndef) and t.func == F and len(t.args) == 1,
                            lambda t: body.subs(x, t.args[0]))
            if new != e:
                e, changed = new, True
        # parse_latex may give f*(x) as multiplication: Symbol('f')*(...)
        if not changed:
            break
    return e


@handler
def function_eval(ctx):
    defs = _func_defs(ctx)
    if not defs:
        return None
    core = question_core(ctx)
    low = core.lower()
    if re.search(r"(inverse|f\^\{?-1|domain|range|zero|root|minimum|maximum|largest|smallest|how many|sum of all|graph|for what|solve|asymptote|period|such that|satisf|polynomial of degree|for all|for every|for each|whenever)", ctx.lflat):
        return None
    m = re.search(r"(?:what is|find|compute|evaluate|calculate|determine|value of)\s*(?:the value of\s*)?§(\d+)§\s*[?.]?\s*$", low)
    if not m:
        return None
    t = clean_latex(ctx.m(int(m.group(1))))
    names = set(defs)
    # rewrite f(…) into explicit function application for parse_latex
    try:
        e = to_expr(t)
    except Exception:
        return None
    e = _apply_defs(e, defs)
    # handle symbol*paren parse: f(2) parsed as f*2
    for name in names:
        if sp.Symbol(name) in e.free_symbols:
            return None
    if not is_const(e):
        return None
    v = nice_const(e)
    if v is None:
        return None
    return finish(ctx, v)


# ---------------------------------------------------------------------------
# Equations and systems

SELECT_WORDS = [
    ("max", r"\b(largest|greatest|maximum|biggest|larger|greater)\b"),
    ("min", r"\b(smallest|least|minimum|smaller|lesser)\b"),
    ("sum", r"\bsum of (?:all )?(?:the )?(?:possible |distinct )?(?:real )?(?:values|solutions|roots)"),
    ("prod", r"\bproduct of (?:all )?(?:the )?(?:possible |distinct )?(?:real )?(?:values|solutions|roots)"),
    ("count", r"\bhow many (?:distinct |different )?(?:real )?(?:values|solutions|roots|numbers|real numbers)"),
    ("all", r"(all (?:possible |real )?(?:values|solutions|roots)|separated by commas|find the (?:real )?roots|all real numbers)"),
]


def _selector(text):
    sel = []
    for name, pat in SELECT_WORDS:
        if re.search(pat, text):
            sel.append(name)
    return sel


def _filter_domain(sols, text):
    out = []
    for s in sols:
        if not s.is_real:
            if s.is_real is False:
                continue
            try:
                if abs(complex(sp.N(s)).imag) > 1e-12:
                    continue
            except Exception:
                continue
        out.append(s)
    if re.search(r"\bpositive\b", text):
        out = [s for s in out if sp.N(s) > 0]
    if re.search(r"\bnegative\b", text):
        out = [s for s in out if sp.N(s) < 0]
    if re.search(r"\bnonzero\b|x\s*\\neq\s*0|\$[a-z]\s*\\neq\s*0\$", text):
        out = [s for s in out if s != 0]
    if re.search(r"\binteger\b", text):
        out = [s for s in out if s.is_integer]
    return out


def _equations(ctx, segs=None):
    eqs = []
    for s in (ctx.maths if segs is None else segs):
        cs = clean_latex(s)
        if "\\begin{cases}" in cs or "\\equiv" in cs or "\\neq" in cs:
            continue
        rows = re.split(r"\\\\|(?<=[^\\]),\s*(?=[^,]*=)|\\text\{\s*and\s*\}|\\quad", cs)
        for row in rows:
            row = row.replace("&", "").strip().rstrip(".,")
            row = re.sub(r"^[a-z]\s*:\s*", "", row)
            if row.count("=") != 1 or re.search(r"[<>]|\\[lg]eq|\\le|\\ge", row):
                continue
            l, r = row.split("=")
            if re.fullmatch(r"\s*[a-zA-Z]\s*\(\s*[a-z]\s*\)\s*", l):
                continue  # function definition
            try:
                eqs.append(sp.Eq(to_expr(l), to_expr(r)))
            except Exception:
                return None
    return eqs


@handler
def solve_equations(ctx):
    full = ctx.lflat
    core = question_core(ctx)
    low = core.lower()
    if ctx.has_asy:
        return None
    if re.search(r"(function|graph|parabola|circle|line|sequence|polynomial|integer solutions|ordered pairs|digits?|inverse|domain|range|maximum value|minimum value|inequalit|for all|vertex|intercept|asymptote|tangent|perpendicular|parallel|complex)", full):
        return None
    if _func_defs(ctx):
        return None
    eqs = _equations(ctx)
    if not eqs:
        return None
    if any(re.search(r"<|>|\\[lg]eq?\b|\\l[et]\b|\\g[et]\b", s) for s in ctx.maths):
        return None  # range constraints: left to numeric_root
    unknowns = set()
    for e in eqs:
        unknowns |= e.free_symbols
    unknowns = sorted(unknowns, key=str)
    if not unknowns or len(unknowns) > 4 or len(eqs) < len(unknowns) and len(eqs) != 1:
        if not (len(eqs) == 1 and len(unknowns) <= 2):
            return None
    # target
    target = None
    m = re.search(r"(?:what is|find|compute|determine|evaluate|calculate|what's)(?: the value of| the (?:positive |negative |numerical )?value(?:s)? of| all (?:possible )?values of| the product| the sum)?\s*(?:the (?:product|sum) )?§(\d+)§\s*(?:\?|\.|,|$| if| when| given| such| that)", low)
    m2 = re.search(r"solve for §(\d+)§|value of §(\d+)§|values of §(\d+)§|for §(\d+)§\s*[:.]", low)
    tseg = None
    if m and "=" not in ctx.m(int(m.group(1))):
        tseg = ctx.m(int(m.group(1)))
    elif m2:
        k = next(g for g in m2.groups() if g)
        if "=" not in ctx.m(int(k)):
            tseg = ctx.m(int(k))
    if tseg is not None:
        try:
            target = to_expr(tseg)
        except Exception:
            return None
    elif len(unknowns) == 1:
        target = unknowns[0]
    else:
        return None
    if target.free_symbols - set(unknowns):
        return None
    reals = [sp.Symbol(str(u), real=True) for u in unknowns]
    rep = dict(zip(unknowns, reals))
    eqs_r = [e.subs(rep) for e in eqs]
    target_r = target.subs(rep)
    if len(eqs) == 1 and len(unknowns) == 2:
        # one equation, two unknowns: only if target is one unknown and the other is given numerically elsewhere
        return None
    sols = sp.solve(eqs_r, reals, dict=True)
    if not sols:
        return None
    vals = []
    for s in sols:
        if len(s) < len(reals) and not target_r.free_symbols <= set(s):
            # underdetermined: target may still be fixed
            v = sp.simplify(target_r.subs(s))
            if v.free_symbols:
                return None
        else:
            v = sp.simplify(target_r.subs(s))
        if v.free_symbols:
            return None
        if sp.count_ops(v) > 30:
            v = nice_const(v)
            if v is None:
                return None
        # verify against original equations numerically
        ok = True
        for e in eqs_r:
            try:
                d = complex(sp.N((e.lhs - e.rhs).subs(s), 30)) if not (e.lhs - e.rhs).subs(s).free_symbols else 0
                if abs(d) > 1e-9:
                    ok = False
            except Exception:
                pass
        if ok:
            vals.append(v)
    text = ctx.lflat
    if not re.search(r"complex", text):
        vals = _filter_domain(vals, low)
    uniq = []
    for v in vals:
        if not any(sp.simplify(v - u) == 0 for u in uniq):
            uniq.append(v)
    sel = _selector(text)
    if "count" in sel:
        return str(len(uniq))
    if not uniq:
        return None
    if "sum" in sel:
        return finish(ctx, sp.simplify(sum(uniq)))
    if "prod" in sel:
        return finish(ctx, sp.simplify(sp.prod(uniq)))
    if len(uniq) == 1:
        return finish(ctx, uniq[0])
    if "max" in sel and "min" not in sel:
        return finish(ctx, max(uniq, key=lambda v: float(sp.N(v))))
    if "min" in sel and "max" not in sel:
        return finish(ctx, min(uniq, key=lambda v: float(sp.N(v))))
    if "all" in sel or re.search(r"roots|solutions", low):
        return ", ".join(finish(ctx, v) for v in sorted(uniq, key=lambda v: float(sp.N(v))))
    return None


# ---------------------------------------------------------------------------
# Domain, asymptotes, inequalities


@handler
def domain(ctx):
    low = ctx.low
    if "domain" not in low:
        return None
    if re.search(r"(range|integer|how many|sum|product|not in the domain|excluded|a \+ b|smallest|largest)", low):
        if not re.search(r"what real values of §\d+§ are not in the domain", low):
            return None
    defs = _func_defs(ctx)
    if len(defs) != 1:
        return None
    x, e = list(defs.values())[0]
    xr = sp.Symbol(str(x), real=True)
    e = e.subs(x, xr)
    if e.has(sp.Piecewise):
        return None
    from sympy.calculus.util import continuous_domain
    dom = continuous_domain(e, xr, sp.S.Reals)
    if re.search(r"not in the domain", low):
        comp = sp.S.Reals - dom
        if isinstance(comp, sp.FiniteSet):
            return ", ".join(fmt(a) for a in sorted(comp.args, key=lambda v: float(v)))
        return None
    return fmt_interval(dom)


@handler
def horizontal_asymptote(ctx):
    low = ctx.low
    if not re.search(r"horizontal asymptote", low) or not re.search(r"(what value of §\d+§|at what value of §\d+§|equation of the horizontal|find the horizontal|what is the horizontal)", low):
        return None
    for s in ctx.maths:
        cs = clean_latex(s)
        if "=" in cs and "\\frac" in cs:
            l, r = cs.split("=", 1)
            e = to_expr(r)
            x = _poly_var(e)
            if x is None:
                return None
            a, b = sp.limit(e, x, sp.oo), sp.limit(e, x, -sp.oo)
            if a != b or not a.is_finite:
                return None
            return fmt(a)
    return None


@handler
def inequality(ctx):
    core = question_core(ctx)
    low = core.lower()
    if not re.match(r"\s*(solve|find all (?:real )?(?:values of §\d+§|§\d+§|x) (?:such that|that satisfy|which satisfy|for which)|for what (?:real )?values of §\d+§ is)", low):
        return None
    ms = ctx.math_in(core)
    ineqs = [s for s in ms if re.search(r"<|>|\\[lg]eq?|\\le|\\ge", clean_latex(s))]
    if len(ineqs) != 1:
        return None
    cs = clean_latex(ineqs[0]).replace("\\leq", "<=").replace("\\geq", ">=").replace("\\lt", "<").replace("\\gt", ">")
    parts = re.split(r"(<=|>=|<|>)", cs)
    if len(parts) not in (3, 5):
        return None
    exprs = [to_expr(p) for p in parts[::2]]
    fs = set()
    for e in exprs:
        fs |= e.free_symbols
    if len(fs) != 1:
        return None
    x = fs.pop()
    xr = sp.Symbol(str(x), real=True)
    exprs = [e.subs(x, xr) for e in exprs]
    ops = {"<": sp.Lt, ">": sp.Gt, "<=": sp.Le, ">=": sp.Ge}
    conds = [ops[parts[1]](exprs[0], exprs[1])]
    if len(parts) == 5:
        conds.append(ops[parts[3]](exprs[1], exprs[2]))
    sol = sp.S.Reals
    for c in conds:
        sol = sol.intersect(sp.solve_univariate_inequality(c, xr, relational=False))
    if re.search(r"integer", ctx.lflat):
        return None
    return fmt_interval(sol)


# ---------------------------------------------------------------------------
# Single-variable optimisation


@handler
def optimize_1var(ctx):
    low = ctx.lflat.lower()
    m = re.search(r"(minimum|maximum|smallest possible|largest possible|least possible|greatest possible) value of", low)
    if not m:
        return None
    ms = ctx.maths
    # objective: the segment right after "value of"
    k = re.search(r"value of\s*§(\d+)§", ctx.low)
    if not k:
        return None
    obj_s = ctx.m(int(k.group(1)))
    if "=" in obj_s:
        return None
    obj = to_expr(obj_s)
    fs = obj.free_symbols
    if len(fs) != 1:
        return None
    x = fs.pop()
    xr = sp.Symbol(str(x), real=True)
    obj = obj.subs(x, xr)
    dom = sp.S.Reals
    for s in ms:
        cs = clean_latex(s).replace("\\leq", "<=").replace("\\geq", ">=")
        if s == obj_s:
            continue
        if re.search(r"<|>", cs) and set(re.findall(r"[a-z]", re.sub(r"\\[a-z]+", "", cs))) <= {str(x)}:
            parts = re.split(r"(<=|>=|<|>)", cs)
            ex = [to_expr(p).subs(x, xr) for p in parts[::2]]
            ops = {"<": sp.Lt, ">": sp.Gt, "<=": sp.Le, ">=": sp.Ge}
            for i in range(len(ex) - 1):
                dom = dom.intersect(sp.solve_univariate_inequality(ops[parts[2 * i + 1]](ex[i], ex[i + 1]), xr, relational=False))
        elif re.search(r"[a-z]", re.sub(r"\\[a-z]+", "", cs)) and s != obj_s and "=" in cs:
            return None  # constraints with other variables
    if re.search(r"\b(real number|all real|real values)\b", low) is None and dom == sp.S.Reals and re.search(r"positive", low):
        dom = sp.Interval.open(0, sp.oo)
    want_min = m.group(1) in ("minimum", "smallest possible", "least possible")
    from sympy.calculus.util import continuous_domain
    dom = dom.intersect(continuous_domain(obj, xr, sp.S.Reals))
    crit = sp.solve(sp.diff(obj, xr), xr)
    cands = [c for c in crit if c.is_real and dom.contains(c) == sp.true]
    # endpoints
    ends = []
    for iv in (dom.args if isinstance(dom, sp.Union) else [dom]):
        if isinstance(iv, sp.Interval):
            for ep, op in ((iv.start, iv.left_open), (iv.end, iv.right_open)):
                if ep.is_finite and not op:
                    ends.append(ep)
                elif ep.is_finite or True:
                    pass
    vals = [sp.simplify(obj.subs(xr, c)) for c in cands + ends]
    if not vals:
        return None
    best = min(vals, key=lambda v: float(sp.N(v))) if want_min else max(vals, key=lambda v: float(sp.N(v)))
    # check boundary behaviour (limits at open ends / infinities) does not beat best
    for iv in (dom.args if isinstance(dom, sp.Union) else [dom]):
        if isinstance(iv, sp.Interval):
            for ep, d in ((iv.start, "+"), (iv.end, "-")):
                L = sp.limit(obj, xr, ep, d) if ep.is_finite else sp.limit(obj, xr, ep)
                if L.is_infinite or L.is_finite:
                    if want_min and (L == -sp.oo or (L.is_finite and float(sp.N(L)) < float(sp.N(best)) - 1e-12)):
                        return None
                    if not want_min and (L == sp.oo or (L.is_finite and float(sp.N(L)) > float(sp.N(best)) + 1e-12)):
                        return None
    return finish(ctx, best)


# ---------------------------------------------------------------------------
# Generic constant evaluation (last resort)

EVAL_Q = re.compile(
    r"^\s*(?:compute|evaluate|calculate|simplify|find|what is|what's|determine|rationalize the denominator(?: of)?|express|write|"
    r"find the value of|what is the value of|compute the value of|evaluate the expression|simplify the expression|simplify the following(?: expression)?(?: to a simplified fraction)?|"
    r"what is the (?:positive )?(?:value|result) of|find the (?:exact )?value of|simplify and write the result with a rational denominator)\s*"
    r"(?:the following)?\s*[:]?\s*§(\d+)§\s*(?:in your head|exactly|as a (?:common )?fraction(?: in lowest terms)?|in simplest (?:radical )?form|as a decimal)?\s*[.?!:]?\s*$")


@handler
def evaluate_constant(ctx):
    core = question_core(ctx)
    low = core.lower()
    m = EVAL_Q.match(low)
    if not m:
        # "Compute: $...$" with text after colon
        m = re.match(r"^\s*(?:compute|evaluate|simplify|calculate)\s*:?\s*§(\d+)§\s*[.?]?\s*$", low)
    if not m:
        return None
    s = ctx.m(int(m.group(1)))
    if "=" in s or "\\equiv" in s:
        return None
    cs = clean_latex(s)
    if "\\ldots" in cs:
        v = _eval_series(cs)
        if v is None:
            return None
        return finish(ctx, sp.Integer(v))
    e = to_expr(s, degrees="\\circ" in s)
    if not is_const(e):
        # an expression to simplify
        if re.match(r"\s*simplify", low) and len(e.free_symbols) <= 3:
            r = sp.simplify(e)
            if r.is_polynomial(*r.free_symbols):
                r = sp.expand(r)
            return fmt(r)
        return None
    v = nice_const(e)
    if v is None:
        return None
    return finish(ctx, v)


@handler
def bare_arithmetic(ctx):
    # "What is 2.43 - 1.2?", "Add 313.9 to 12.6", "Round 6287215 to the nearest ten thousand"
    low = question_core(ctx).lower().strip()
    m = re.fullmatch(r"add (-?\d+(?:\.\d+)?) to (-?\d+(?:\.\d+)?)\.?", low)
    if m:
        return fmt(sp.Rational(m.group(1)) + sp.Rational(m.group(2)))
    m = re.fullmatch(r"subtract (-?\d+(?:\.\d+)?) from (-?\d+(?:\.\d+)?)\.?", low)
    if m:
        return fmt(sp.Rational(m.group(2)) - sp.Rational(m.group(1)))
    m = re.fullmatch(r"(?:what is|find|compute) (-?\d+(?:\.\d+)?) ([-+*/x]|times|plus|minus|divided by) (-?\d+(?:\.\d+)?)\s*\?", low)
    if m:
        a, op, b = sp.Rational(m.group(1)), m.group(2), sp.Rational(m.group(3))
        v = {"+": a + b, "plus": a + b, "-": a - b, "minus": a - b, "*": a * b, "x": a * b,
             "times": a * b, "/": a / b, "divided by": a / b}[op]
        return finish(ctx, v)
    return None


def _order(first, before):
    names = [h.__name__ for h in HANDLERS]
    f = HANDLERS.pop(names.index(first))
    HANDLERS.insert([h.__name__ for h in HANDLERS].index(before), f)


_order("congruence_substitute", "remainder_numeric")


# ---------------------------------------------------------------------------
# More handlers (second batch)


@handler
def floor_phrase(ctx):
    low = question_core(ctx).lower()
    m = re.search(r"(greatest integer (?:less than or equal to|less than|that is less than)|least integer (?:greater than or equal to|greater than))\s+§(\d+)§\s*[.?]?\s*(?:\(.*\))?\s*$", low)
    if not m:
        return None
    e = to_expr(ctx.m(int(m.group(2))))
    if not is_const(e):
        return None
    kind = m.group(1)
    if kind.startswith("greatest"):
        f = sp.floor(e)
        if "less than or equal" not in kind and sp.simplify(e - f) == 0:
            f -= 1
        return str(int(f))
    c = sp.ceiling(e)
    if "or equal" not in kind and sp.simplify(e - c) == 0:
        c += 1
    return str(int(c))


@handler
def power_of(ctx):
    m = re.search(r"what power of (\d+) (?:is equal to|equals|gives) (\d+)", ctx.low)
    if not m:
        return None
    a, b = int(m.group(1)), int(m.group(2))
    return finish(ctx, sp.nsimplify(sp.log(b) / sp.log(a)))


@handler
def radical_conjugate(ctx):
    m = re.search(r"(product|sum) of (?:the number )?§(\d+)§ and its (?:radical )?conjugate", ctx.low)
    if not m:
        return None
    e = to_expr(ctx.m(int(m.group(2))))
    a, b = e.as_independent(sp.Pow, as_Add=True)
    if not b.has(sp.Pow) or not a.is_Rational:
        return None
    conj = a - b
    v = sp.expand(e * conj) if m.group(1) == "product" else sp.expand(e + conj)
    return fmt(v)


def _roots_names(ctx):
    """Find 'a, b, c are the roots of P' or 'Let r, s, t be the roots of P'."""
    txt = ctx.plain
    m = re.search(r"((?:§\d+§,?\s*)+(?:and\s+§\d+§)?)\s*(?:are|be)\s+the\s+(?:three |four |two |distinct |complex |real )*(?:roots|zeros|solutions)\s+(?:of|to)\s+(?:the (?:equation|polynomial)\s+)?§(\d+)§", txt)
    if not m:
        m2 = re.search(r"the (?:roots|zeros|solutions) of §(\d+)§ (?:are|be) ((?:§\d+§,?\s*)+(?:and\s+§\d+§)?)", txt)
        if not m2:
            return None
        names_part, poly_k = m2.group(2), int(m2.group(1))
    else:
        names_part, poly_k = m.group(1), int(m.group(2))
    names = []
    for k in re.findall(r"§(\d+)§", names_part):
        for piece in clean_latex(ctx.m(int(k))).split(","):
            piece = piece.strip()
            if piece:
                names.append(piece)
    if not names:
        return None
    return names, poly_k


@handler
def root_symmetric(ctx):
    got = _roots_names(ctx)
    if not got:
        return None
    names, k = got
    syms = []
    for n in names:
        try:
            syms.append(to_expr(n))
        except Exception:
            return None
    if not all(isinstance(t, sp.Symbol) for t in syms):
        return None
    cs = clean_latex(ctx.m(k))
    if cs.count("=") == 1:
        l, r = cs.split("=")
        e = to_expr(l) - to_expr(r)
    elif "=" in cs:
        return None
    else:
        e = to_expr(cs)
    e = sp.together(e)
    num, den = sp.fraction(e)
    x = _poly_var(num)
    if x is None:
        return None
    P = sp.Poly(sp.expand(num), x)
    if P.degree() != len(syms):
        return None
    # target expression
    core = question_core(ctx)
    low = core.lower()
    tm = None
    for mm in re.finditer(r"(?:compute|find|evaluate|what is|determine|calculate)(?: the value of)?\s*§(\d+)§", low):
        tm = mm
    if tm is None:
        mm = re.search(r"§(\d+)§\s*,?\s*given that", low)
        tm = mm
    if tm is None:
        return None
    tseg = ctx.m(int(tm.group(1)))
    if "=" in tseg:
        return None
    T = to_expr(tseg)
    if not T.free_symbols <= set(syms):
        return None
    rts = P.nroots(n=60, maxsteps=200)
    if len(rts) != len(syms):
        return None
    vals = []
    for perm in itertools.permutations(rts):
        try:
            v = sp.N(T.subs(dict(zip(syms, perm))), 50)
        except Exception:
            return None
        vals.append(v)
        if len(vals) >= 6:
            break
    scale = max(1, abs(vals[0]))
    if any(abs(v - vals[0]) > sp.Float(10) ** -30 * scale for v in vals):
        return None  # not symmetric
    v = vals[0]
    re_ = sp.nsimplify(sp.re(v), rational=True, tolerance=sp.Float(10) ** -30)
    im_ = sp.nsimplify(sp.im(v), rational=True, tolerance=sp.Float(10) ** -30)
    cand = re_ + sp.I * im_
    if abs(sp.N(cand, 50) - v) > sp.Float(10) ** -28 * scale:
        return None
    if max(abs(sp.denom(re_)), abs(sp.denom(im_))) > 10 ** 6:
        return None
    return finish(ctx, cand)


def _vec_points(ctx):
    """Named points / vectors: 'A = (1,-11,2)' or OA = pmatrix."""
    pts = {}
    for s in ctx.maths:
        cs = clean_latex(s)
        for m in re.finditer(r"([A-Z])\s*=\s*\(([^()]*)\)", cs):
            try:
                pts[m.group(1)] = sp.Matrix([to_expr(t) for t in m.group(2).split(",")])
            except Exception:
                pass
        m = re.search(r"\\overrightarrow\{(O)([A-Z])\}\s*=\s*(\\begin\{pmatrix\}.*?\\end\{pmatrix\})", cs, re.S)
        if m:
            pts["O"] = None
            pts[m.group(2)] = _matrix(m.group(3))
    if "O" in pts and pts["O"] is None:
        dims = {v.shape for k, v in pts.items() if v is not None}
        if len(dims) == 1:
            pts["O"] = sp.zeros(*dims.pop())
        else:
            del pts["O"]
    return pts


@handler
def triangle_from_points(ctx):
    low = ctx.low
    pts = _vec_points(ctx)
    am = re.search(r"area of (?:the )?triangle (?:§(\d+)§|([A-Z]{3}))", ctx.plain, re.I)
    gm = re.search(r"(?:compute|find|what is) §(\d+)§,? in degrees", low)
    if gm:
        t = clean_latex(ctx.m(int(gm.group(1))))
        mm = re.fullmatch(r"\\angle\s*([A-Z])([A-Z])([A-Z])", t)
        if not mm or not all(c in pts for c in mm.groups()):
            return None
        A, B, C = (pts[c] for c in mm.groups())
        u, v = A - B, C - B
        cosang = sp.simplify(u.dot(v) / sp.sqrt(u.dot(u) * v.dot(v)))
        ang = sp.simplify(sp.acos(cosang) * 180 / sp.pi)
        if not ang.is_Rational:
            return None
        return fmt(ang)
    if am:
        name = am.group(2) or re.sub(r"[^A-Z]", "", clean_latex(ctx.m(int(am.group(1)))))
        if len(name) != 3 or not all(c in pts for c in name):
            return None
        A, B, C = (pts[c] for c in name)
        if A.shape[0] == 2:
            A, B, C = (sp.Matrix([p[0], p[1], 0]) for p in (A, B, C))
        cr = (B - A).cross(C - A)
        return finish(ctx, sp.simplify(sp.sqrt(cr.dot(cr)) / 2))
    return None


@handler
def triangle_vertices_area(ctx):
    m = re.search(r"area of (?:the )?triangle (?:with|whose) vertices (?:are )?(?:at )?§(\d+)§,? §?(\d+)?§?,? and §(\d+)§", ctx.low)
    if not m:
        m = re.search(r"area of (?:the )?triangle (?:with|whose) vertices (?:are )?(?:at )?§(\d+)§", ctx.low)
        if not m:
            return None
        pts = _points(ctx, "§%s§" % m.group(1))
    else:
        pts = _points(ctx, " ".join("§%s§" % g for g in m.groups() if g))
    if len(pts) != 3 or any(len(p) != 2 for p in pts):
        return None
    (x1, y1), (x2, y2), (x3, y3) = pts
    a = sp.Abs((x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))) / 2
    return finish(ctx, sp.simplify(a))


@handler
def heron(ctx):
    m = re.search(r"area of a triangle (?:whose|with) sides? (?:measure|of lengths?|lengths|of length|are|measuring)? ?(\d+(?:\.\d+)?), (\d+(?:\.\d+)?),? and (\d+(?:\.\d+)?)", ctx.low)
    if not m:
        return None
    a, b, c = (sp.Rational(x) for x in m.groups())
    s_ = (a + b + c) / 2
    v = s_ * (s_ - a) * (s_ - b) * (s_ - c)
    if v <= 0:
        return None
    return finish(ctx, sp.sqrt(v))


@handler
def intercept_count(ctx):
    m = re.search(r"how many (x|y)-intercepts does the graph of (?:the (?:parabola|curve|equation|function) )?§(\d+)§ have", ctx.low.replace("§", "§").replace("$", ""))
    if not m:
        m = re.search(r"how many §(\d+)§-intercepts does the graph of (?:the (?:parabola|curve|equation|function) )?§(\d+)§ have", ctx.low)
        if not m:
            return None
        axis = clean_latex(ctx.m(int(m.group(1))))
        k = int(m.group(2))
    else:
        axis, k = m.group(1), int(m.group(2))
    eq = to_eq(ctx.m(k))
    xs, ys = sp.Symbol("x", real=True), sp.Symbol("y", real=True)
    eq = eq.subs({sp.Symbol("x"): xs, sp.Symbol("y"): ys})
    if axis == "y":
        sols = sp.solve(eq.subs(xs, 0), ys)
    elif axis == "x":
        sols = sp.solve(eq.subs(ys, 0), xs)
    else:
        return None
    sols = [s for s in sols if s.is_real]
    return str(len(set(sols)))


@handler
def undefined_count(ctx):
    m = re.search(r"for how many (?:real )?values of §(\d+)§ is (?:the expression )?§(\d+)§ (?:not defined|undefined)", ctx.low)
    if not m:
        m2 = re.search(r"what (?:real )?values? of §(\d+)§ (?:is|are|make) (?:the expression )?§(\d+)§ (?:not defined|undefined)", ctx.low)
        if not m2:
            return None
        m = m2
        want = "list"
    else:
        want = "count"
    x = to_expr(ctx.m(int(m.group(1))))
    e = to_expr(ctx.m(int(m.group(2))))
    xr = sp.Symbol(str(x), real=True)
    e = e.subs(x, xr)
    num, den = sp.fraction(e)
    bad = set(s for s in sp.solve(den, xr) if s.is_real)
    if want == "count":
        return str(len(bad))
    return ", ".join(fmt(b) for b in sorted(bad, key=float))


@handler
def integer_in_range(ctx):
    m = re.search(r"what (?:integer|whole number) §(\d+)§ satisf(?:ies|y) §(\d+)§", ctx.low)
    if not m:
        return None
    x = to_expr(ctx.m(int(m.group(1))))
    cs = clean_latex(ctx.m(int(m.group(2)))).replace("\\leq", "<=").replace("\\geq", ">=")
    parts = re.split(r"(<=|>=|<|>)", cs)
    if len(parts) not in (3, 5):
        return None
    ex = [to_expr(p) for p in parts[::2]]
    ops = {"<": lambda a, b: a < b, ">": lambda a, b: a > b, "<=": lambda a, b: a <= b, ">=": lambda a, b: a >= b}
    hits = []
    for n in range(-1000, 1001):
        vals = [sp.nsimplify(e.subs(x, n)) for e in ex]
        if all(ops[parts[2 * i + 1]](vals[i], vals[i + 1]) for i in range(len(vals) - 1)):
            hits.append(n)
    if len(hits) == 1:
        return str(hits[0])
    if re.search(r"how many", ctx.low):
        return str(len(hits))
    return None


@handler
def reflect_point(ctx):
    low = ctx.low
    if "reflect" not in low:
        return None
    pts = _points(ctx)
    if not pts:
        return None
    p = list(pts[0])
    if len(p) != 2:
        return None
    steps = re.findall(r"reflected (?:over|across|about|in) (?:the )?(?:vertical |horizontal )?(?:line )?(?:§(\d+)§|(the x-axis|the y-axis|x-axis|y-axis))", low)
    if not steps:
        return None
    for k, axis in steps:
        if axis:
            if "x-axis" in axis:
                p = [p[0], -p[1]]
            else:
                p = [-p[0], p[1]]
            continue
        cs = clean_latex(ctx.m(int(k)))
        mm = re.fullmatch(r"([xy])\s*=\s*(-?[\d./]+)", cs)
        if mm:
            c = sp.Rational(mm.group(2))
            if mm.group(1) == "x":
                p = [2 * c - p[0], p[1]]
            else:
                p = [p[0], 2 * c - p[1]]
        elif re.fullmatch(r"y\s*=\s*x", cs):
            p = [p[1], p[0]]
        elif re.fullmatch(r"y\s*=\s*-x", cs):
            p = [-p[1], -p[0]]
        else:
            return None
    if not re.search(r"(resulting point|coordinates of the image|what (?:are|is) the (?:coordinates|point)|final image|image)", low):
        return None
    return "(" + ", ".join(fmt(c) for c in p) + ")"


@handler
def complex_rotation(ctx):
    m = re.search(r"§(\d+)§ rotation around (?:the origin|§(\d+)§) in the (counter-?clockwise|clockwise) direction is applied to §(\d+)§", ctx.low)
    if not m:
        return None
    ang = to_expr(ctx.m(int(m.group(1))), degrees=True)
    c = to_expr(ctx.m(int(m.group(2)))) if m.group(2) else sp.Integer(0)
    z = to_expr(ctx.m(int(m.group(4))))
    ang = sp.simplify(ang)
    if m.group(3) == "clockwise":
        ang = -ang
    w = sp.expand_complex(sp.simplify(c + (z - c) * sp.exp(sp.I * ang)))
    if w.free_symbols:
        return None
    return fmt(w)


@handler
def roots_of_unity_order(ctx):
    m = re.search(r"smallest positive integer §(\d+)§ such that all the roots of §(\d+)§ are §\d+§ roots of unity", ctx.low)
    if not m:
        return None
    eq = clean_latex(ctx.m(int(m.group(2))))
    e = to_expr(eq.split("=")[0]) - (to_expr(eq.split("=")[1]) if "=" in eq else 0)
    z = _poly_var(e)
    if z is None:
        return None
    rts = sp.Poly(e, z).all_roots() if False else sp.roots(sp.Poly(e, z), multiple=True)
    if len(rts) != sp.Poly(e, z).degree():
        return None
    for n in range(1, 500):
        if all(sp.simplify(sp.expand(r ** n) - 1) == 0 or abs(complex(sp.N(r ** n, 30)) - 1) < 1e-20 for r in rts):
            return str(n)
    return None


@handler
def mean_unknown(ctx):
    m = re.search(r"(?:arithmetic )?(?:mean|average) of ((?:(?:§\d+§|-?\d+(?:\.\d+)?),? (?:and )?)+)is (?:§(\d+)§|(-?\d+(?:\.\d+)?))\. what is the value of §(\d+)§", ctx.low)
    if not m:
        return None
    items = re.findall(r"§(\d+)§|(-?\d+(?:\.\d+)?)", m.group(1))
    terms = [to_expr(ctx.m(int(a))) if a else sp.Rational(b) for a, b in items]
    avg = to_expr(ctx.m(int(m.group(2)))) if m.group(2) else sp.Rational(m.group(3))
    x = to_expr(ctx.m(int(m.group(4))))
    sol = sp.solve(sp.Eq(sum(terms) / len(terms), avg), x)
    if len(sol) != 1:
        return None
    return finish(ctx, sol[0])


@handler
def circle_props(ctx):
    low = ctx.low
    m = re.search(r"(center|radius|area|circumference)(?: and radius)? of (?:the )?circle (?:with|whose|given by|defined by)? ?(?:the )?(?:equation )?§(\d+)§", low)
    if not m:
        m = re.search(r"(?:the )?circle (?:with )?(?:equation )?§(\d+)§.*?(?:find|what is|compute) (?:the )?(center|radius|area|circumference)", low)
        if not m:
            return None
        what, k = m.group(2), int(m.group(1))
    else:
        what, k = m.group(1), int(m.group(2))
    if re.search(r"(for what value|what value of|tangent|intersect|point)", low):
        return None
    eq = to_eq(ctx.m(k))
    x, y = sp.Symbol("x"), sp.Symbol("y")
    e = sp.expand(eq.lhs - eq.rhs)
    if e.free_symbols != {x, y}:
        return None
    P = sp.Poly(e, x, y)
    a = P.coeff_monomial(x ** 2)
    if a == 0 or P.coeff_monomial(y ** 2) != a or P.coeff_monomial(x * y) != 0 or P.total_degree() != 2:
        return None
    e = sp.expand(e / a)
    P = sp.Poly(e, x, y)
    h = -P.coeff_monomial(x) / 2
    kk = -P.coeff_monomial(y) / 2
    r2 = h ** 2 + kk ** 2 - P.coeff_monomial(1)
    if r2 <= 0:
        return None
    if what == "center":
        return "(%s, %s)" % (fmt(h), fmt(kk))
    if what == "radius":
        return finish(ctx, sp.sqrt(r2))
    if what == "area":
        return finish(ctx, sp.pi * r2)
    return finish(ctx, 2 * sp.pi * sp.sqrt(r2))


@handler
def circle_radius_param(ctx):
    # "For what value of c will the circle with equation ... have a radius of length 1?"
    m = re.search(r"for what value of §(\d+)§ will the circle with equation §(\d+)§ have a radius of (?:length )?(?:§(\d+)§|(\d+))", ctx.low)
    if not m:
        return None
    c = to_expr(ctx.m(int(m.group(1))))
    eq = to_eq(ctx.m(int(m.group(2))))
    r = to_expr(ctx.m(int(m.group(3)))) if m.group(3) else sp.Integer(m.group(4))
    x, y = sp.Symbol("x"), sp.Symbol("y")
    e = sp.expand(eq.lhs - eq.rhs)
    P = sp.Poly(e, x, y)
    a = P.coeff_monomial(x ** 2)
    if a == 0:
        return None
    e = sp.expand(e / a)
    P = sp.Poly(e, x, y)
    h = -P.coeff_monomial(x) / 2
    k = -P.coeff_monomial(y) / 2
    const = P.coeff_monomial(1)
    sol = sp.solve(sp.Eq(h ** 2 + k ** 2 - const, r ** 2), c)
    if len(sol) != 1:
        return None
    return fmt(sol[0])


@handler
def line_through_points(ctx):
    low = ctx.low
    m = re.search(r"(slope|y-intercept|x-intercept) of the line (?:passing |that passes |going )?through (?:the points )?§(\d+)§ and §(\d+)§", low)
    if not m:
        return None
    pts = _points(ctx, "§%s§ §%s§" % (m.group(2), m.group(3)))
    if len(pts) != 2:
        return None
    (x1, y1), (x2, y2) = pts
    if x1 == x2:
        return None
    s_ = (y2 - y1) / (x2 - x1)
    if m.group(1) == "slope":
        return finish(ctx, s_)
    b = y1 - s_ * x1
    if m.group(1) == "y-intercept":
        return finish(ctx, b)
    if s_ == 0:
        return None
    return finish(ctx, -b / s_)


@handler
def polygon_angles(ctx):
    low = ctx.low
    m = re.search(r"interior angle of a regular (\w+)", low)
    names = {"triangle": 3, "square": 4, "pentagon": 5, "hexagon": 6, "heptagon": 7, "octagon": 8, "nonagon": 9,
             "decagon": 10, "dodecagon": 12}
    if m and m.group(1) in names and re.search(r"(measure|how many degrees|what is)", low) and "exterior" not in low:
        n = names[m.group(1)]
        return fmt(sp.Rational(180 * (n - 2), n))
    m = re.search(r"interior angle is (\d+(?:\.\d+)?) times the measure of an exterior angle", low)
    if m and "how many sides" in low:
        k = sp.Rational(m.group(1))
        # interior = k * exterior, interior + exterior = 180
        ext = sp.Rational(180) / (k + 1)
        n = 360 / ext
        return str(n) if n.is_Integer else None
    m = re.search(r"(?:each )?(interior|exterior) angle (?:of a regular polygon )?(?:measures|is|has measure) (?:§(\d+)§|(\d+(?:\.\d+)?))(?: degrees)?.*how many sides", low)
    if m:
        a = to_expr(ctx.m(int(m.group(2))), degrees=False) if m.group(2) else sp.Rational(m.group(3))
        ext = a if m.group(1) == "exterior" else 180 - a
        n = sp.Rational(360) / ext
        return str(n) if n.is_Integer else None
    m = re.search(r"sum of the (?:measures of the )?interior angles of a (?:convex )?polygon (?:with|having) (\d+) sides", low)
    if m:
        return str(180 * (int(m.group(1)) - 2))
    return None


@handler
def numeric_root(ctx):
    """One equation, one unknown, where exact solving failed: scan for sign changes,
    refine, and accept only a single root that has a short exact form."""
    import mpmath as mp
    low = question_core(ctx).lower()
    if ctx.has_asy or _func_defs(ctx):
        return None
    if re.search(r"(function|graph|sequence|polynomial|integer|digit|inverse|domain|range|maximum|minimum|all |sum|product|how many|complex|roots)", ctx.lflat.lower()):
        return None
    eqs = _equations(ctx)
    if not eqs or len(eqs) != 1:
        return None
    eq = eqs[0]
    fs = eq.free_symbols
    if len(fs) != 1:
        return None
    x = fs.pop()
    if not re.search(r"(solve for|find|what is|value of)", low):
        return None
    degrees = any("\\circ" in s for s in ctx.maths)
    lo, hi = (0, 360) if degrees else (-100, 100)
    for s in ctx.maths:
        cs = clean_latex(s).replace("\\leq", "<=").replace("\\geq", ">=")
        m = re.fullmatch(r"(-?\d+)\s*<=?\s*%s\s*<=?\s*(-?\d+)" % re.escape(str(x)), cs)
        if m:
            lo, hi = int(m.group(1)), int(m.group(2))
    expr = eq.lhs - eq.rhs
    if degrees:
        expr = expr  # angles were already converted to radians by to_expr
    f = sp.lambdify(x, expr, "mpmath")
    mp.mp.dps = 40
    roots = []
    steps = 4000
    prev = None
    for k in range(steps + 1):
        t = lo + (hi - lo) * k / steps
        try:
            v = f(mp.mpf(t))
            v = mp.re(v) if abs(mp.im(v)) < 1e-20 else None
        except Exception:
            v = None
        if v is not None and prev is not None and prev[1] * v < 0:
            try:
                r = mp.findroot(f, (prev[0], t), solver="anderson")
                if abs(f(r)) < 1e-25:
                    roots.append(r)
            except Exception:
                pass
        if v is not None and v == 0:
            roots.append(mp.mpf(t))
        prev = (t, v) if v is not None else None
    uniq = []
    for r in roots:
        if all(abs(r - u) > 1e-12 for u in uniq):
            uniq.append(r)
    if len(uniq) != 1:
        return None
    r = sp.nsimplify(sp.Float(uniq[0], 40), [sp.pi] if not degrees else [], tolerance=1e-25, rational=False)
    if r.has(sp.Float) or sp.count_ops(r) > 8 or abs(sp.N(r, 40) - sp.Float(uniq[0], 40)) > 1e-25:
        return None
    return finish(ctx, r)
