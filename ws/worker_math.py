"""Maths worker: penlogic-math (parts/math, live) plus a small plain-English expression reader.

Methods: word_problem(text) -> GSM8K-style solver; expression(text) -> MATH handlers, then SymPy on
the expression read from plain English (linear equations, powers, percentages, words for operators).
"""
import json, re, subprocess, sys, warnings
warnings.filterwarnings("ignore")
import os  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import partdirs as _parts  # noqa: E402  (ws/partdirs.py: live part folders in the unified tree)
MATH = _parts.path("math")          # parts/math (live penlogic-math)
FILES = ["mathsolve.py", "latexmath.py", "gsm_solver.py", "gsm_weights.json"]
sys.path.insert(0, MATH)

import sympy as sp  # noqa: E402
import mathsolve, gsm_solver  # noqa: E402

MODEL, THR = gsm_solver.load_model()
frozen = _parts.version("math")

NUM = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}


def clean(v):
    try:
        v = sp.nsimplify(v)
        if v.is_Integer:
            return int(v)
        if v.is_Rational or v.is_Float:
            f = float(v)
            return int(f) if f == int(f) else round(f, 6)
    except Exception:
        pass
    return None


def plain(text):
    """Read an arithmetic expression or a one-variable equation written in plain English."""
    s = text.strip().rstrip("?.!").strip()
    s = re.sub(r"^(?:(?:please|now|then|first)\s+)*", "", s, flags=re.I)
    s = re.sub(r"^(?:solve(?: for [a-z])?:?|compute|evaluate|calculate|work out|find|what is|what's|simplify)\s+", "", s, flags=re.I)
    s = re.sub(r"^(?:the (?:value|result) of)\s+", "", s, flags=re.I)
    s = re.sub(r"^(?:the )?(?:solution|answer|root|value of [a-z]) (?:of|to|in|from)\s+", "", s, flags=re.I)
    low = s.lower()
    low = re.sub(r"\b(" + "|".join(NUM) + r")\b", lambda m: str(NUM[m.group(1)]), low)
    low = re.sub(r"(\d+(?:\.\d+)?)\s*%\s*of\s*", r"(\1/100)*", low)
    low = re.sub(r"(\d+(?:\.\d+)?)\s*percent of\s*", r"(\1/100)*", low)
    low = re.sub(r"\bthe product of (.+?) and (.+)$", r"(\1)*(\2)", low)
    low = re.sub(r"\bthe sum of (.+?) and (.+)$", r"(\1)+(\2)", low)
    low = re.sub(r"\bthe difference (?:between|of) (.+?) and (.+)$", r"(\1)-(\2)", low)
    low = re.sub(r"\s*(?:to|raised to) the (?:power|exponent) of\s*", "**", low)
    for a, b in ((r"\bsquared\b", "**2"), (r"\bcubed\b", "**3"), (r"\^", "**"), (r"\btimes\b|×|\bmultiplied by\b", "*"),
                 (r"\bplus\b|\badded to\b", "+"), (r"\bminus\b", "-"), (r"\bdivided by\b|÷", "/"), (r"\bover\b", "/")):
        low = re.sub(a, b, low)
    low = re.sub(r"(\d)\s*([a-z])\b", r"\1*\2", low)              # 3x -> 3*x
    low = re.sub(r"(\d|\))\s*\(", r"\1*(", low)                  # 4(x - 2) -> 4*(x - 2), (a)(b) -> (a)*(b)
    low = re.sub(r"\)\s*(\d|[a-z]\b)", r")*\1", low)
    if not re.fullmatch(r"[\d\s+\-*/().=a-z]+", low) or not re.search(r"\d", low):
        return None
    letters = set(re.findall(r"[a-z]+", low))
    if len(letters) > 1 or any(len(w) > 1 for w in letters):
        return None
    try:
        if "=" in low:
            if low.count("=") != 1 or not letters:
                return None
            x = sp.Symbol(letters.pop())
            l, r = low.split("=")
            sol = sp.solve(sp.sympify(l) - sp.sympify(r), x)
            return (clean(sol[0]), str(x)) if len(sol) == 1 else None
        if letters:
            return None
        return clean(sp.sympify(low))
    except Exception:
        return None


def word_problem(text, strict=True):
    ans, conf, expr = gsm_solver.solve(text, MODEL, THR if strict else None)
    if ans is None:
        return {"value": None, "conf": conf, "expr": expr}
    return {"value": clean(ans), "conf": conf, "expr": expr}


def word_problem_ranked(text, k=12):
    """The solver's distinct answers in score order: [{value, expr, score}]."""
    prob = gsm_solver.extract(text)
    Q = prob["quants"] + prob["consts"]
    out, seen = [], set()
    for sc, t, _ in gsm_solver.rank(prob, MODEL, K=12):
        v = clean(t[0])
        if v is None or v in seen:
            continue
        seen.add(v)
        out.append({"value": v, "expr": gsm_solver.tree_str(t, Q), "score": round(sc, 3)})
        if len(out) >= k:
            break
    return {"ranked": out}


def expression(text):
    text = re.sub(r"\b(?:lcm|LCM)\b", "least common multiple", text)
    text = re.sub(r"\b(?:gcd|GCD|hcf|HCF|gcf|GCF)\b", "greatest common divisor", text)
    v = plain(text)
    if isinstance(v, tuple):
        return {"value": v[0], "var": v[1], "via": "plain"}
    if v is not None:
        return {"value": v, "via": "plain"}
    text = text.strip()
    if not text.endswith(("?", ".", "!")):
        text += "?"                       # the MATH handlers expect a finished sentence
    for q in (text, re.sub(r"(\d[\d\s+\-*/^()x=.]*\d)", r"$\1$", text)):
        try:
            ans, how = mathsolve.solve(q, timeout=5, total=10)
        except Exception:
            ans = None
        if ans:
            try:
                v = clean(sp.sympify(str(ans).replace("\\", "").replace("{", "(").replace("}", ")")))
            except Exception:
                v = None
            if v is not None:
                return {"value": v, "via": "mathsolve:" + str(how)}
    return {"value": None}


def main():
    print(json.dumps({"ready": True, "frozen": frozen}), flush=True)
    for line in sys.stdin:
        req = json.loads(line)
        try:
            m = req.pop("method")
            out = {"word_problem": word_problem, "expression": expression, "word_problem_ranked": word_problem_ranked}[m](**req)
        except (Exception, MemoryError) as e:
            out = {"error": f"{type(e).__name__}: {e}"[:300]}
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
