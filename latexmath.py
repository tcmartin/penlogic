"""LaTeX to SymPy conversion and answer formatting shared by the MATH handlers."""
import re

import sympy as sp
from sympy.parsing.latex import parse_latex

I_SYM = sp.Symbol("i")
E_SYM = sp.Symbol("e")

WORD_NUMS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100, "thousand": 1000,
}
ORDINALS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
    "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12, "thirteenth": 13,
    "fourteenth": 14, "fifteenth": 15, "sixteenth": 16, "seventeenth": 17, "eighteenth": 18,
    "nineteenth": 19, "twentieth": 20, "thirtieth": 30, "fortieth": 40, "fiftieth": 50,
    "hundredth": 100, "thousandth": 1000,
}

MATH_RE = re.compile(r"\$\$(.+?)\$\$|\$(.+?)\$|\\\[(.+?)\\\]|\\\((.+?)\\\)", re.S)


def extract_math(text):
    """Return (list of math strings, text with math replaced by §k§ markers)."""
    maths = []

    def rep(m):
        s = next(g for g in m.groups() if g is not None).strip()
        tail = ""
        mm = re.search(r"\s*([.,;:?!])\s*$", s)
        if mm and not s.endswith("\\."):
            tail = mm.group(1)
            s = s[:mm.start()].strip()
        maths.append(s)
        return " §%d§%s " % (len(maths) - 1, tail)

    plain = MATH_RE.sub(rep, text)
    return maths, plain


def clean_latex(s):
    s = s.strip()
    s = re.sub(r"\\(?:begin|end)\{align\*?\}", "", s)
    s = s.replace("\\displaystyle", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\middle", "")
    for sp_ in ("\\!", "\\,", "\\;", "\\:", "\\quad", "\\qquad", "~"):
        s = s.replace(sp_, " ")
    s = re.sub(r"(?<!\\)\\ ", " ", s)
    s = s.replace("dfrac", "frac").replace("tfrac", "frac")
    s = s.replace("\\dbinom", "\\binom").replace("\\tbinom", "\\binom")
    s = s.replace("\\cdots", "\\ldots").replace("\\dotsb", "\\ldots").replace("\\dots", "\\ldots")
    s = s.replace("\\le ", "\\leq ").replace("\\ge ", "\\geq ")
    s = re.sub(r"\\le(?![a-z])", r"\\leq", s)
    s = re.sub(r"\\ge(?![a-z])", r"\\geq", s)
    s = s.replace("\\lvert", "|").replace("\\rvert", "|").replace("\\vert", "|")
    s = s.replace("\\|", "|")
    s = s.replace("\\operatorname", "")
    s = s.replace("\\mathop", "")
    s = re.sub(r"\\mathbf\{([A-Za-z])\}", r"\1", s)
    s = re.sub(r"\\bold\{([A-Za-z])\}", r"\1", s)
    # digit group separators: 912,\!673 (\! already removed), 10{,}000, or a bare 1,000,000
    s = re.sub(r"(\d)\{,\}(?=\d{3})", r"\1", s)
    if re.fullmatch(r"-?\d{1,3}(,\s*\d{3})+(\.\d+)?", s.replace(" ", "")):
        s = s.replace(",", "").replace(" ", "")
    s = s.replace("\\%", "/100")
    s = s.replace("\\times", "\\cdot").replace("\\ast", "\\cdot")
    s = re.sub(r"\\text\{\s*\}", "", s)
    return s.strip()


def _looks_grouped(s):
    # treat "1,000" style grouping only when every comma group has exactly 3 digits
    for m in re.finditer(r"\d+(?:,\d+)+", s.replace(" ", "")):
        groups = m.group(0).split(",")
        if all(len(g) == 3 for g in groups[1:]) and len(groups[0]) <= 3:
            continue
        return False
    return True


def _degrees(s):
    # 20^\circ -> (20*pi/180) ; x^\circ -> (x*pi/180)
    s = re.sub(r"([0-9.]+|[a-z])\s*\^\s*\{?\\circ\}?", r"(\\frac{\1\\pi}{180})", s)
    s = s.replace("\\circ", "")
    return s


LOG10 = False  # set by the caller when the problem says log means base 10


def to_expr(s, degrees=False, subs_constants=True):
    """Parse one LaTeX expression. Returns a SymPy expression or raises."""
    s = clean_latex(s)
    if degrees or "\\circ" in s:
        s = _degrees(s)
    s = s.rstrip(".,;:? ")
    s = re.sub(r"\\log_(\d)(\d+)", r"\\log_{\1}{\2}", s)
    s = re.sub(r"\\log_\{(\d+)\}\s*(\d+)", r"\\log_{\1}{\2}", s)
    s = re.sub(r"\\log_(\d)\s*\(", r"\\log_{\1}(", s)
    s = re.sub(r"\\sqrt(\d)", r"\\sqrt{\1}", s)
    s = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s*(\d)\s*\{", r"\\frac{\1}{", s)
    s = re.sub(r"\\frac\{([^{}]*)\}\s*(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = s.replace("\\mod", "\\bmod")
    if LOG10:
        s = re.sub(r"\\log(?!_)", r"\\log_{10}", s)
    if re.search(r"[a-zA-Z]\(", s) is None:
        pass
    expr = parse_latex(s)
    # parse_latex builds unevaluated Mul/Add/Pow; rebuild them so 137/500 becomes a Rational
    expr = expr.replace(lambda t: t.is_Mul or t.is_Add or t.is_Pow, lambda t: t.func(*t.args))
    if subs_constants:
        expr = expr.subs({I_SYM: sp.I, E_SYM: sp.E, sp.Symbol('pi'): sp.pi})
        expr = expr.replace(lambda x: isinstance(x, sp.log) and len(x.args) == 2 and x.args[1] == sp.E,
                            lambda x: sp.log(x.args[0]))

    return expr


def to_eq(s, **kw):
    """Parse 'a = b' into a SymPy Eq or expression (a - b)."""
    s = clean_latex(s)
    if s.count("=") != 1:
        raise ValueError("not a single equation")
    a, b = s.split("=")
    return sp.Eq(to_expr(a, **kw), to_expr(b, **kw))


def is_const(e):
    try:
        return not e.free_symbols
    except AttributeError:
        return False


def nice_const(v, prec=60):
    """Exact simplification of a constant, confirmed numerically. Returns expr or None."""
    v = sp.sympify(v)
    try:
        v = v.doit()
    except Exception:
        pass
    if v.is_Rational:
        return v
    num = sp.N(v, prec)
    if not num.is_number:
        return None
    cand = []
    try:
        s = sp.nsimplify(sp.simplify(v))
        cand.append(s)
    except Exception:
        pass
    try:
        cand.append(sp.radsimp(sp.simplify(v)))
    except Exception:
        pass
    for extra in ([], [sp.pi], [sp.sqrt(2)], [sp.sqrt(3)], [sp.sqrt(5)]):
        try:
            cand.append(sp.nsimplify(num, extra, tolerance=sp.Float(10) ** (-(prec - 15)), rational=False))
        except Exception:
            pass
    best = None
    for c in cand:
        if c is None:
            continue
        if c.has(sp.Integral, sp.Sum, sp.Limit, sp.Derivative, sp.Product) or c.has(sp.Float):
            continue
        try:
            cn = sp.N(c, prec)
            ok = abs(complex(cn) - complex(num)) <= 1e-30 * max(1, abs(complex(num)))
        except Exception:
            ok = False
        if not ok:
            continue
        if best is None or sp.count_ops(c) < sp.count_ops(best):
            best = c
    if best is not None and sp.count_ops(best) > 25:
        return None
    return best


def fmt(v):
    """Format a SymPy value (or list) as a LaTeX answer string."""
    if isinstance(v, (list, tuple)):
        return ", ".join(fmt(x) for x in v)
    v = sp.sympify(v)
    if isinstance(v, sp.Float):
        f = float(v)
        if abs(f - round(f)) < 1e-12:
            return str(int(round(f)))
        return ("%.10f" % f).rstrip("0").rstrip(".")
    if v.is_Rational and v.q != 1:
        sgn = "-" if v < 0 else ""
        return "%s\\frac{%d}{%d}" % (sgn, abs(v.p), v.q)
    return sp.latex(v)


def fmt_interval(s):
    """Format a SymPy set of reals as interval notation."""
    if isinstance(s, sp.Union):
        return " \\cup ".join(fmt_interval(a) for a in s.args)
    if isinstance(s, sp.Interval):
        lo = "-\\infty" if s.start == -sp.oo else fmt(s.start)
        hi = "\\infty" if s.end == sp.oo else fmt(s.end)
        return ("(" if s.left_open else "[") + lo + ", " + hi + (")" if s.right_open else "]")
    if isinstance(s, sp.FiniteSet):
        return ", ".join(fmt(a) for a in sorted(s.args, key=lambda x: float(x)))
    if s == sp.S.Reals:
        return "(-\\infty, \\infty)"
    raise ValueError("cannot format set")


def word_number(w):
    w = w.lower().strip()
    if w in WORD_NUMS:
        return WORD_NUMS[w]
    if re.fullmatch(r"\d+", w):
        return int(w)
    m = re.fullmatch(r"(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[- ](one|two|three|four|five|six|seven|eight|nine)", w)
    if m:
        return WORD_NUMS[m.group(1)] + WORD_NUMS[m.group(2)]
    return None
