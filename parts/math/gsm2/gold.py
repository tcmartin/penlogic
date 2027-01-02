"""Read the worked solutions of GSM8K train into small programs.

Each <<expr=result>> step becomes an expression whose leaves are
  Q<i>  the i-th quantity of the problem text,
  R<j>  the result of an earlier step,
  C<v>  a constant not found in the text.
Only dev-train solutions are read for learning.
"""
import ast
import re
from fractions import Fraction

from quant import extract

ANN = re.compile(r"<<([^<>=]+)=([^<>]+)>>")


def _frac(x):
    try:
        return Fraction(x).limit_denominator(10 ** 6)
    except (ValueError, ZeroDivisionError):
        return None


def parse_steps(solution):
    steps = []
    for expr, res in ANN.findall(solution):
        expr = expr.replace(",", "").replace("$", "").replace("x", "*").replace("X", "*").replace("÷", "/")
        expr = re.sub(r"(\d)\s*%", r"\1", expr)
        res = res.replace(",", "").replace("$", "").strip().rstrip("%")
        try:
            tree = ast.parse(expr.strip(), mode="eval").body
        except SyntaxError:
            return None
        r = _frac(res)
        if r is None:
            return None
        steps.append((tree, r))
    return steps


def _ev(node):
    if isinstance(node, ast.Constant):
        return Fraction(str(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_ev(node.operand)
    if isinstance(node, ast.BinOp):
        a, b = _ev(node.left), _ev(node.right)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Div):
            return a / b
        if isinstance(node.op, ast.Pow):
            return a ** int(b)
    raise ValueError


def to_program(question, solution):
    """Return (prob, steps) where steps are nested tuples over ('Q',i)/('R',j)/('C',v)."""
    prob = extract(question)
    steps = parse_steps(solution)
    if not steps:
        return prob, None
    qv = [q["val"] for q in prob["quants"]]
    results = []
    used = set()

    def leaf(v):
        for j in range(len(results) - 1, -1, -1):
            if results[j] == v:
                return ("R", j)
        cands = [i for i, x in enumerate(qv) if x == v]
        if not cands:
            cands = [i for i, q in enumerate(prob["quants"]) if q["pct"] and qv[i] / 100 == v]
        if cands:
            fresh = [i for i in cands if i not in used]
            i = (fresh or cands)[0]
            used.add(i)
            return ("Q", i)
        return ("C", v)

    def conv(node):
        if isinstance(node, ast.Constant):
            return leaf(Fraction(str(node.value)))
        if isinstance(node, ast.UnaryOp):
            return ("neg", conv(node.operand))
        if isinstance(node, ast.BinOp):
            op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Pow: "^"}.get(type(node.op), "?")
            return (op, conv(node.left), conv(node.right))
        raise ValueError

    prog = []
    for tree, r in steps:
        try:
            prog.append(conv(tree))
        except ValueError:
            return prob, None
        results.append(r)
    return prob, prog


def show(t):
    if t[0] in ("Q", "R"):
        return "%s%d" % t
    if t[0] == "C":
        return "C%s" % t[1]
    if t[0] == "neg":
        return "-" + show(t[1])
    return "(%s %s %s)" % (show(t[1]), t[0], show(t[2]))
