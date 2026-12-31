"""Answer checkers. Written before the solvers, and used for both the solver and Qwen.

GSM8K: exact numeric match of the final number.
MATH-500: normalise the LaTeX of both answers, then compare as strings, then as
SymPy expressions (difference simplifies to zero, or numeric values agree to 1e-6
relative). Tuples and intervals compare element by element in order. Bare
comma-separated lists compare as multisets (order of roots does not matter).
"""
import re
import signal
from contextlib import contextmanager

import sympy
from sympy.parsing.latex import parse_latex

# ---------------------------------------------------------------------------
# Generic helpers


@contextmanager
def time_limit(seconds):
    """Limit counted in CPU seconds of this process, so results do not depend on machine load."""
    def handler(signum, frame):
        raise TimeoutError()
    old = signal.signal(signal.SIGVTALRM, handler)
    signal.setitimer(signal.ITIMER_VIRTUAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_VIRTUAL, 0)
        signal.signal(signal.SIGVTALRM, old)


def last_boxed(text):
    """Contents of the last \\boxed{...} or \\fbox{...} in text, or None."""
    if text is None:
        return None
    idx = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if idx < 0:
        return None
    i = text.find("{", idx)
    if i < 0:
        # "\boxed 5" form
        m = re.match(r"\\boxed\s+(\S+)", text[idx:])
        return m.group(1) if m else None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1:j]
    return None


# ---------------------------------------------------------------------------
# GSM8K

NUM_RE = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?|-?\.\d+")


def parse_number(s):
    if s is None:
        return None
    s = s.strip().replace("$", "").replace(",", "").replace("\\!", "")
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    s = s.replace("\\%", "").replace("%", "").strip()
    m = re.fullmatch(r"-?\d+(?:\.\d+)?|-?\.\d+", s)
    if m:
        return float(s)
    m = re.fullmatch(r"\\d?frac\{(-?\d+)\}\{(\d+)\}", s)
    if m:
        return int(m.group(1)) / int(m.group(2))
    nums = NUM_RE.findall(s)
    if len(nums) == 1:
        try:
            return float(nums[0].replace(",", "").replace("$", ""))
        except ValueError:
            return None
    return None


def extract_gsm_answer(completion):
    """Boxed answer if present, otherwise the last number in the text."""
    b = last_boxed(completion)
    if b is not None:
        v = parse_number(b)
        if v is not None:
            return v
    nums = NUM_RE.findall(completion or "")
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", "").replace("$", ""))
    except ValueError:
        return None


def gsm_correct(pred, gold):
    if pred is None:
        return False
    return abs(float(pred) - float(gold)) < 1e-6


# ---------------------------------------------------------------------------
# MATH-500 normalisation

_TEXT_UNITS = r"(?:units?|degrees?|cm|m|km|inches?|inch|feet|ft|meters?|centimeters?|miles?|hours?|minutes?|seconds?|days?|dollars?|cents?|square|sq|cubic|mph|pounds?|ounces?|years?|people|ways|students?|marbles?|points?|calories|yards?|grams?|liters?)"


def _strip_outer_braces(s):
    while s.startswith("{") and s.endswith("}"):
        depth = 0
        ok = True
        for i, c in enumerate(s):
            depth += c == "{"
            depth -= c == "}"
            if depth == 0 and i < len(s) - 1:
                ok = False
                break
        if not ok:
            break
        s = s[1:-1].strip()
    return s


def normalize_latex(s):
    if s is None:
        return None
    s = str(s).strip()
    had_thin = "\\!" in s
    s = s.replace("\n", " ")
    s = s.strip("$ ")
    s = re.sub(r"^\\\(|\\\)$", "", s)
    s = s.replace("\\displaystyle", "")
    s = s.replace("\\left", "").replace("\\right", "")
    for sp in ("\\!", "\\,", "\\;", "\\:", "\\quad", "\\qquad", "~"):
        s = s.replace(sp, "")
    s = re.sub(r"(?<!\\)\\ ", "", s)
    s = s.replace("dfrac", "frac").replace("tfrac", "frac")
    s = s.replace("\\le ", "\\leq ").replace("\\ge ", "\\geq ")
    s = s.replace("^\\circ", "").replace("^{\\circ}", "").replace("\\circ", "")
    s = s.replace("\\degree", "")
    s = s.replace("\\%", "").replace("%", "")
    s = s.replace("\\$", "").replace("$", "")
    s = re.sub(r"\\mbox\{", r"\\text{", s)
    s = re.sub(r"\\textbf\{", r"\\text{", s)
    s = re.sub(r"\\mathrm\{", r"\\text{", s)
    # remove trailing unit words
    s = re.sub(r"\\text\{\s*" + _TEXT_UNITS + r"[^}]*\}\s*$", "", s).strip()
    s = re.sub(r"\s+" + _TEXT_UNITS + r"(\^\d)?\s*$", "", s).strip()
    # "x \\in [-2,7]" -> "[-2,7]"
    s = re.sub(r"^[a-z]\s*\\in\s*", "", s)
    # "x = 5" -> "5" (single leading variable)
    m = re.fullmatch(r"([a-zA-Z]|\\theta|\\alpha|\\beta)\s*=\s*(.+)", s)
    if m and "=" not in m.group(2):
        s = m.group(2)
    s = s.rstrip(".").strip()
    s = _strip_outer_braces(s)
    # \text{(C)} -> (C)
    m = re.fullmatch(r"\\text\{(.*)\}", s)
    if m:
        s = m.group(1).strip()
    # 1,000 or 10,\!080 -> 1000, but only when the whole answer is one grouped number
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s.replace(" ", "")) and (had_thin or " " not in s):
        s = s.replace(",", "").replace(" ", "")
    s = re.sub(r"\s+", " ", s).strip()
    # sqrt3 -> sqrt{3}, frac12 -> frac{1}{2}
    s = re.sub(r"\\sqrt(\d)", r"\\sqrt{\1}", s)
    s = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\{([^{}]*)\}(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac(\d)\{", r"\\frac{\1}{", s)
    if s.startswith("0.") is False and re.fullmatch(r"\.\d+", s):
        s = "0" + s
    return s


def _split_top(s, sep=","):
    parts, depth, cur = [], 0, ""
    for c in s:
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        if c == sep and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += c
    parts.append(cur)
    return [p.strip() for p in parts]


def _matrix_entries(s):
    m = re.search(r"\\begin\{[pbv]?matrix\}(.*)\\end\{[pbv]?matrix\}", s)
    if not m:
        return None
    rows = [r for r in m.group(1).split("\\\\")]
    return [[c.strip() for c in r.split("&")] for r in rows if r.strip()]


_PARSE_CACHE = {}


def to_sympy(s):
    """Parse a normalised LaTeX string to a SymPy expression, or None."""
    if s in _PARSE_CACHE:
        return _PARSE_CACHE[s]
    out = None
    try:
        with time_limit(3):
            out = _to_sympy(s)
    except Exception:
        out = None
    _PARSE_CACHE[s] = out
    return out


def _to_sympy(s):
    t = s
    if t in ("\\infty", "infty", "\\infinity"):
        return sympy.oo
    if t in ("-\\infty",):
        return -sympy.oo
    t = t.replace("\\pi", "\\pi ")
    # plain numbers fast path
    if re.fullmatch(r"-?\d+(\.\d+)?", t):
        return sympy.nsimplify(t, rational=True) if "." in t else sympy.Integer(t)
    # a^\circ etc already removed; handle "\sqrt[3]{x}" fine in parse_latex
    t = re.sub(r"\\text\{[^}]*\}", "", t).strip()
    if not t:
        return None
    t = t.replace("\\cdot", "*") if False else t
    expr = parse_latex(t)
    return expr


def _num_equal(a, b):
    try:
        with time_limit(5):
            if a == b:
                return True
            d = sympy.simplify(a - b)
            if d == 0:
                return True
            fa = complex(sympy.N(a, 30))
            fb = complex(sympy.N(b, 30))
            scale = max(1.0, abs(fa), abs(fb))
            return abs(fa - fb) <= 1e-6 * scale
    except Exception:
        return False


def _interval(s):
    m = re.fullmatch(r"([\(\[])(.*)([\)\]])", s)
    if not m:
        return None
    parts = _split_top(m.group(2))
    if len(parts) != 2:
        return None
    return m.group(1), parts, m.group(3)


def math_equal(pred, gold, _depth=0):
    """True when the predicted answer matches the gold MATH answer."""
    if pred is None or gold is None:
        return False
    p = normalize_latex(pred)
    g = normalize_latex(gold)
    if p == g:
        return True
    if p.replace(" ", "") == g.replace(" ", ""):
        return True
    if not p or not g or _depth > 3:
        return False
    # "a \\pm b" stands for the two values a + b and a - b
    if "\\pm" in g and "\\pm" not in p and g.count("\\pm") == 1 and "," not in g:
        a, b = g.split("\\pm")
        a = a.strip() or "0"
        return math_equal(p, "%s + %s, %s - %s" % (a, b, a, b), _depth + 1)
    if "\\pm" in p and "\\pm" not in g and p.count("\\pm") == 1 and "," not in p:
        a, b = p.split("\\pm")
        a = a.strip() or "0"
        return math_equal("%s + %s, %s - %s" % (a, b, a, b), g, _depth + 1)
    # union of intervals
    if "\\cup" in g or "\\cup" in p:
        gp = [x.strip() for x in g.split("\\cup")]
        pp = [x.strip() for x in p.split("\\cup")]
        return len(gp) == len(pp) and all(math_equal(a, b, _depth + 1) for a, b in zip(pp, gp))
    # matrices / vectors
    gm, pm = _matrix_entries(g), _matrix_entries(p)
    if gm is not None or pm is not None:
        if gm is None or pm is None or len(gm) != len(pm):
            return False
        return all(len(r1) == len(r2) and all(math_equal(a, b, _depth + 1) for a, b in zip(r1, r2))
                   for r1, r2 in zip(pm, gm))
    # intervals and tuples, ordered
    gi, pi = _interval(g), _interval(p)
    if gi and pi:
        if gi[0] != pi[0] or gi[2] != pi[2]:
            # (a,b) tuples always use round brackets; mismatch means different intervals
            return False
        return all(math_equal(a, b, _depth + 1) for a, b in zip(pi[1], gi[1]))
    gt = _split_top(g[1:-1]) if g.startswith("(") and g.endswith(")") else None
    pt = _split_top(p[1:-1]) if p.startswith("(") and p.endswith(")") else None
    if gt is not None and pt is not None and (len(gt) > 1 or len(pt) > 1):
        return len(gt) == len(pt) and all(math_equal(a, b, _depth + 1) for a, b in zip(pt, gt))
    # unordered lists
    gl, pl = _split_top(g), _split_top(p)
    if len(gl) > 1 or len(pl) > 1:
        if len(gl) != len(pl):
            return False
        used = [False] * len(gl)
        for a in pl:
            for j, b in enumerate(gl):
                if not used[j] and math_equal(a, b, _depth + 1):
                    used[j] = True
                    break
            else:
                return False
        return True
    # equations: compare both sides of "y = ..." forms as differences
    if g.count("=") == 1 and p.count("=") == 1:
        gl_, gr_ = g.split("=")
        pl_, pr_ = p.split("=")
        if normalize_latex(gl_) == normalize_latex(pl_):
            return math_equal(pr_, gr_, _depth + 1)
        return False
    if "=" in g or "=" in p:
        return False
    # multiple choice letters like (C) vs C
    if re.fullmatch(r"\(?[A-Ea-e]\)?", g) and re.fullmatch(r"\(?[A-Ea-e]\)?", p):
        return g.strip("()").upper() == p.strip("()").upper()
    # text answers
    if re.fullmatch(r"[A-Za-z ]{2,}", g) or re.fullmatch(r"[A-Za-z ]{2,}", p):
        return g.lower().strip() == p.lower().strip()
    a = to_sympy(p)
    b = to_sympy(g)
    if a is None or b is None:
        return False
    return _num_equal(a, b)
