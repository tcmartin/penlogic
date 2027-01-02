"""From a read task to an answer: the learner, the grid search and execution, then one decision.

Every attempt is returned with its evidence so chat can log it as an episode and the calibration can be refitted
from scored answers.
"""
import re
import time

from . import decide, grids, learner
from .execute import run
from .values import show
from .read import words_of as _words


def rivals(r, ratio=0.9):
    """Programs that explain every example (full leave-one-out) nearly as well as the chosen one but answer the query
    differently: a perturbation check on the hypothesis, not on the data. Their existence means the examples don't
    pin the rule down."""
    top = float(r.get("confidence") or 0)
    out = []
    for prog, conf, loo, ans in r.get("alts") or []:
        full = isinstance(loo, (list, tuple)) and len(loo) == 2 and loo[1] and loo[0] == loo[1]
        if full and conf >= ratio * top and ans is not None and ans != r.get("answer") and prog != r.get("program"):
            out.append([prog, round(conf, 3)])
    return out[:3]


DIGIT_TERM = re.compile(r"\bnd\(|\bds\(|digit|revdigits|ndigits|\brd\(")


def unidentified(examples, query, program):
    """A program term that is constant on every example input says nothing about its own form, so the program can't
    be trusted where that term changes. Digit terms are the common case: on one-digit inputs the number of digits is
    always 1 and the digit sum is the number itself, so x*x + ndigits(x) fits x*x + 1 until the query has two digits."""
    xs = [x for x, _ in examples]
    if not all(isinstance(x, int) for x in xs) or not isinstance(query, int) or not DIGIT_TERM.search(program):
        return False
    nd = {len(str(abs(x))) for x in xs}
    return len(nd) == 1 and len(str(abs(query))) not in nd


def equation(eq, var):
    """Solve one equation in one unknown with SymPy (implicit multiplication: 2(x + 1), 3x); the solution is
    substituted back and must be unique and exact."""
    try:
        import sympy as sp
        from sympy.parsing.sympy_parser import parse_expr, standard_transformations, implicit_multiplication_application, convert_xor
        tr = standard_transformations + (implicit_multiplication_application, convert_xor)
        lhs, rhs = eq.split("=", 1)
        x = sp.Symbol(var)
        L, R = parse_expr(lhs, transformations=tr, local_dict={var: x}), parse_expr(rhs, transformations=tr, local_dict={var: x})
        sols = [s for s in sp.solve(sp.Eq(L, R), x) if s.is_real]
        if len(sols) != 1 or sp.simplify((L - R).subs(x, sols[0])) != 0:
            return {"value": None, "n": len(sols)}
        v = sp.nsimplify(sols[0])
        val = int(v) if v.is_Integer else (float(v) if v.is_Rational and v.q in (2, 4, 5, 8, 10, 20, 25, 50, 100) else str(v))
        return {"value": val, "n": 1}
    except Exception as e:
        return {"value": None, "error": type(e).__name__}


def probes(x):
    """New inputs of the same kind as an example input."""
    if isinstance(x, list) and len(x) >= 2:
        return [x[::-1], x[1:] + x[:1], x + x[:1]]
    if isinstance(x, str) and len(x) >= 2:
        return [x[::-1], x + x[0], x[1:]]
    if isinstance(x, int) and not isinstance(x, bool):
        return [x + 1, 2 * x + 3, abs(x) + 7]
    return []


def agree_on_probes(task, code, need=3):
    """True when the learner, from the same examples, answers `need` new inputs exactly as the program does."""
    from ws import workers
    exs = [(a[0], b) for a, b in task.examples if len(a) == 1]
    if len(exs) != len(task.examples) or len(exs) < 3:
        return False                 # with two examples the learner's leave-one-out can't vouch for anything
    seen = {repr(a) for a, _ in exs}
    qs = [q for a, _ in exs for q in probes(a) if repr(q) not in seen][:need]
    if len(qs) < need:
        return False
    for q in qs:
        run_ = workers.get("code").call("run", code=code, name=task.code or "f", args=[q])
        if run_.get("value") is None:
            return False
        r = learner.solve([[a, b] for a, b in exs], q)
        if r.get("error") or r.get("refused") or r.get("answer") != run_["value"]:
            return False
    return True


def solve(task):
    """-> {'answer': value|None, 'reply': str|None, 'route': str, 'evidence': {...}}"""
    t0 = time.time()
    decide.LAST.clear()
    ev, ans, route = {}, None, task.kind
    if task.kind == "print":
        r = run(task.code)
        ev = {"ok": r["ok"], "error": r["error"][:120]}
        out = r["stdout"].rstrip("\n")
        if r["ok"] and out.strip() and decide.answer("print:ok", 0.95):
            ans = out
    elif task.kind == "function":
        from ws import workers
        r = workers.get("code")._call("write6", timeout=300, examples=task.examples, description=task.rest, name=task.code)
        ev = {k: r.get(k) for k in ("p_right", "refused", "source", "n", "error")}
        if r.get("code") and not r.get("error"):
            if not r.get("refused") and decide.answer("function:freeze6", 0.8):
                ans = "```python\n" + r["code"].replace("\r\n", "\n").strip() + "\n```"
            elif r.get("refused"):
                # a second, independent synthesiser: the learner must predict the same outputs as the program on new
                # inputs made from the examples (agreement of two routes on data neither has seen)
                ev["agree"] = agree_on_probes(task, r["code"])
                if ev["agree"] and decide.answer("function:agree", 0.85):
                    ans = "```python\n" + r["code"].replace("\r\n", "\n").strip() + "\n```"
    elif task.kind == "equation":
        r = equation(task.query, task.code)
        ev = r
        if r.get("value") is not None and decide.answer("equation:checked", 0.97):
            ans = r["value"]
    elif task.kind == "sequence":
        r = learner.next_term(task.query)
        ev = {k: r.get(k) for k in ("answer", "confidence", "refused", "program", "error")}
        if not r.get("error") and not r.get("refused") and r.get("answer") is not None \
                and decide.answer("sequence:icl", 0.85):
            ans = r["answer"]
    elif task.kind == "examples":
        r = learner.solve(task.examples, task.query, text=_words(task.rest))
        ev = {k: r.get(k) for k in ("answer", "confidence", "refused", "program", "kind", "version", "error")}
        ev["rivals"] = rivals(r)
        ev["unidentified"] = unidentified(task.examples, task.query, str(r.get("program")))
        if not r.get("error") and not r.get("refused") and r.get("answer") is not None:
            if ev["rivals"]:
                route = "examples:ambiguous"      # another program fits every example as well and answers differently
            elif ev["unidentified"]:
                route = "examples:unidentified"   # a term of the program was constant on the examples
            elif decide.answer("examples:" + str(r.get("kind")), 0.85):
                ans = r["answer"]
    elif task.kind == "grid":
        a = grids.arc(task.examples, task.query)
        r = learner.solve(task.examples, task.query)
        la = r.get("answer") if not r.get("error") and not r.get("refused") else None
        ev = {"arc": a.get("answer") is not None, "lodo": a.get("lodo"), "learner": la is not None,
              "learner_kind": r.get("kind"), "agree": la is not None and la == a.get("answer"),
              "program": r.get("program"), "version": r.get("version")}
        hits, trials = a.get("lodo") or (0, 0)
        arc_sure = a.get("answer") is not None and trials >= 2 and hits == trials
        if ev["agree"] and decide.answer("grid:agree", 0.9):
            ans, route = la, "grid:agree"
        elif arc_sure and la is None and decide.answer("grid:lodo", 0.8):
            ans, route = a["answer"], "grid:lodo"
        elif la is not None and not arc_sure and decide.answer("grid:learner", 0.75):
            ans, route = la, "grid:learner"           # the learner's refusal is calibrated; arcsolve's guess isn't
        elif la is not None and arc_sure:
            route = "grid:conflict"                   # two confident routes disagree: refuse
    ev["seconds"] = round(time.time() - t0, 1)
    ev.update({"pattern": decide.LAST.get("pattern"), "p": decide.LAST.get("p")})
    return {"answer": ans, "reply": None if ans is None else (ans if isinstance(ans, str) and task.kind in ("print", "function") else show(ans)),
            "route": route, "evidence": ev}
