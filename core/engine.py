"""From a read task to an answer: the learner, the grid search and execution, then one decision.

Every attempt is returned with its evidence so chat can log it as an episode and the calibration can be refitted
from scored answers.
"""
import time

from . import decide, grids, learner
from .execute import run
from .values import show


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
        if not r.get("error") and not r.get("refused") and r.get("answer") is not None \
                and decide.answer("examples:" + str(r.get("kind")), 0.85):
            ans = r["answer"]
    elif task.kind == "grid":
        a = grids.arc(task.examples, task.query)
        r = learner.solve(task.examples, task.query)
        la = r.get("answer") if not r.get("error") and not r.get("refused") else None
        ev = {"arc": a.get("answer") is not None, "lodo": a.get("lodo"), "learner": la is not None,
              "learner_kind": r.get("kind"), "agree": la is not None and la == a.get("answer"),
              "program": r.get("program"), "version": r.get("version")}
        hits, trials = a.get("lodo") or (0, 0)
        if ev["agree"] and decide.answer("grid:agree", 0.9):
            ans, route = la, "grid:agree"
        elif a.get("answer") is not None and trials >= 2 and hits == trials and decide.answer("grid:lodo", 0.8):
            ans, route = a["answer"], "grid:lodo"
        elif la is not None and a.get("answer") is None and decide.answer("grid:learner", 0.75):
            ans, route = la, "grid:learner"
    ev["seconds"] = round(time.time() - t0, 1)
    return {"answer": ans, "reply": None if ans is None else (ans if isinstance(ans, str) and task.kind == "print" else show(ans)),
            "route": route, "evidence": ev}
