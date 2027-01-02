"""SMT checks (z3) for small integer programs.

Search candidates over integer parameters that use only integer arithmetic,
comparisons, boolean logic, abs/min/max and conditionals are translated to
z3 terms with Python's floor-division and modulo semantics. Two uses:

  distinguish(e1, e2)   an input in a bounded box where the two programs
                        differ, or None if they agree on the whole box
                        (bounded equivalence proof);
  refute(e, prop)       a counterexample to a property predicted from the
                        description (nonneg, monotone, gt/ge/le the argument,
                        int_valued is trivial here) on the bounded box.

z3 is optional: it lives in the project venv (.venv). Without it every
function returns None and the rest of the system runs unchanged.
"""
import ast

try:
    import z3
except Exception:  # z3 not installed (system python)
    z3 = None

BOX = 10 ** 4


class Unsupported(Exception):
    pass


def _tr(node, env):
    if isinstance(node, ast.Expression):
        return _tr(node.body, env)
    if isinstance(node, ast.Constant):
        if type(node.value) is bool:
            return z3.BoolVal(node.value)
        if type(node.value) is int:
            return z3.IntVal(node.value)
        raise Unsupported
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        raise Unsupported
    if isinstance(node, ast.UnaryOp):
        a = _tr(node.operand, env)
        if isinstance(node.op, ast.USub):
            return -a
        if isinstance(node.op, ast.Not):
            return z3.Not(_bool(a))
        raise Unsupported
    if isinstance(node, ast.BinOp):
        a, b = _tr(node.left, env), _tr(node.right, env)
        if not (z3.is_int(a) and z3.is_int(b)):
            raise Unsupported
        op = node.op
        if isinstance(op, ast.Add):
            return a + b
        if isinstance(op, ast.Sub):
            return a - b
        if isinstance(op, ast.Mult):
            return a * b
        if isinstance(op, (ast.FloorDiv, ast.Mod)):
            env["__nz"].append(b != 0)
            q = z3.If(b > 0, a / b, (-a) / (-b))  # z3 '/' is Euclidean; this is floor division
            return q if isinstance(op, ast.FloorDiv) else a - b * q
        if isinstance(op, ast.Pow) and isinstance(node.right, ast.Constant) and type(node.right.value) is int \
                and 0 <= node.right.value <= 4:
            r = z3.IntVal(1)
            for _ in range(node.right.value):
                r = r * a
            return r
        raise Unsupported
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        a, b = _tr(node.left, env), _tr(node.comparators[0], env)
        op = node.ops[0]
        table = {ast.Eq: lambda: a == b, ast.NotEq: lambda: a != b, ast.Lt: lambda: a < b,
                 ast.LtE: lambda: a <= b, ast.Gt: lambda: a > b, ast.GtE: lambda: a >= b}
        for k, f in table.items():
            if isinstance(op, k):
                return f()
        raise Unsupported
    if isinstance(node, ast.BoolOp):
        vals = [_bool(_tr(v, env)) for v in node.values]
        return z3.And(*vals) if isinstance(node.op, ast.And) else z3.Or(*vals)
    if isinstance(node, ast.IfExp):
        return z3.If(_bool(_tr(node.test, env)), _tr(node.body, env), _tr(node.orelse, env))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        args = [_tr(a, env) for a in node.args]
        if node.func.id == "abs" and len(args) == 1:
            return z3.If(args[0] >= 0, args[0], -args[0])
        if node.func.id in ("max", "min") and len(args) == 2:
            a, b = args
            return z3.If(a >= b, a, b) if node.func.id == "max" else z3.If(a <= b, a, b)
        raise Unsupported
    raise Unsupported


def _bool(t):
    if z3.is_bool(t):
        return t
    return t != 0


def translate(expr, params):
    """(z3 term, env, side conditions) or None if outside the supported fragment."""
    if z3 is None:
        return None
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None
    env = {p: z3.Int(p) for p in params}
    env["__nz"] = []
    try:
        t = _tr(tree, env)
    except (Unsupported, z3.Z3Exception, TypeError):
        return None
    return t, env, env["__nz"]


def _box(env, params, lo):
    return [z3.And(env[p] >= lo, env[p] <= BOX) for p in params]


def distinguish(e1, e2, params, nonneg=True, timeout_ms=800):
    """Input (dict) where e1 and e2 differ inside the box, 'equal' if none, None if unknown."""
    a = translate(e1, params)
    b = translate(e2, params)
    if a is None or b is None:
        return None
    t1, env1, nz1 = a
    t2, env2, nz2 = b
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    s.add(*_box(env1, params, 0 if nonneg else -BOX))
    s.add(*nz1, *nz2)
    if z3.is_bool(t1) != z3.is_bool(t2):
        return None
    s.add(t1 != t2)
    r = s.check()
    if r == z3.sat:
        m = s.model()
        return {p: m.eval(env1[p], model_completion=True).as_long() for p in params}
    if r == z3.unsat:
        return "equal"
    return None


def refute(expr, params, prop, nonneg=True, timeout_ms=800):
    """Counterexample (dict) to `prop` for a one-output integer program; 'holds' if proven
    on the box; None if unknown or not expressible."""
    a = translate(expr, params)
    if a is None or z3.is_bool(a[0]):
        return None
    t, env, nz = a
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    s.add(*_box(env, params, 0 if nonneg else -BOX))
    s.add(*nz)
    p0 = env[params[0]]
    if prop == "nonneg":
        s.add(t < 0)
    elif prop in ("gt0", "ge0", "le0"):
        s.add({"gt0": t <= p0, "ge0": t < p0, "le0": t > p0}[prop])
    elif prop == "monotone" and len(params) == 1:
        # f(n + 1) < f(n) for some n in the box
        env2 = {params[0]: p0 + 1, "__nz": []}
        try:
            t2 = _tr(ast.parse(expr, mode="eval"), env2)
        except (Unsupported, z3.Z3Exception, TypeError):
            return None
        s.add(p0 + 1 <= BOX, *env2["__nz"], t2 < t)
    else:
        return None
    r = s.check()
    if r == z3.sat:
        m = s.model()
        return {p: m.eval(env[p], model_completion=True).as_long() for p in params}
    if r == z3.unsat:
        return "holds"
    return None


if __name__ == "__main__":
    print(distinguish("(arg0 * (arg0 + 2))", "((arg0 * (arg0 + 1)) * (arg0 + 2)) // 6", ["arg0"]))
    print(distinguish("(0 == (arg0 % 2))", "(arg0 % 2 == 0)", ["arg0"]))
    print(refute("(arg0 - 2)", ["arg0"], "nonneg"))
    print(refute("(arg0 * arg0) // 3", ["arg0"], "monotone"))
    print(refute("((arg0 % 7) * 3)", ["arg0"], "monotone"))
