"""From a read task to an answer: the learner, the grid search and execution, then one decision.

Every attempt is returned with its evidence so chat can log it as an episode and the calibration can be refitted
from scored answers.
"""
import re
import time

from . import decide, grids, learner
from .execute import run
from .values import show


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


def solve(task):
    """-> {'answer': value|None, 'reply': str|None, 'route': str, 'evidence': {...}}"""
    t0 = time.time()
    ev, ans, route = {}, None, task.kind
    if task.kind == "print":
        r = run(task.code)
        ev = {"ok": r["ok"], "error": r["error"][:120]}
        out = r["stdout"].rstrip("\n")
        if r["ok"] and out.strip() and decide.answer("print:ok", 0.95):
            ans = out
    elif task.kind == "sequence":
        r = learner.next_term(task.query)
        ev = {k: r.get(k) for k in ("answer", "confidence", "refused", "program", "error")}
        if not r.get("error") and not r.get("refused") and r.get("answer") is not None \
                and decide.answer("sequence:icl", 0.85):
            ans = r["answer"]
    elif task.kind == "examples":
        r = learner.solve(task.examples, task.query)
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
    return {"answer": ans, "reply": None if ans is None else (ans if isinstance(ans, str) and task.kind == "print" else show(ans)),
            "route": route, "evidence": ev}
