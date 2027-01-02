"""Grid tasks: the ARC part's program search (arcsolve/) checked by leave-one-demo-out, beside the learner.

arcsolve always ranks some candidate, so its first answer alone is not evidence. Confidence comes from holding out
each demonstration in turn, solving from the rest and checking the held-out output (the ARC agent's lesson: the
gains that held up came with leave-one-demo-out as the check).
"""
import time


def _solve(demos, queries, budget):
    from arcsolve.main import solve
    try:
        preds = solve(demos, queries, budget=budget)
    except Exception:
        return None
    return preds


def arc(demos, test, budget=8.0):
    """{'answer': grid|None, 'second': grid|None, 'lodo': (hits, trials), 'seconds': s}"""
    t0 = time.time()
    preds = _solve(demos, [test], budget)
    out = {"answer": None, "second": None, "lodo": (0, 0)}
    if preds and preds[0]:
        out["answer"] = [list(r) for r in preds[0][0]]
        if len(preds[0]) > 1:
            out["second"] = [list(r) for r in preds[0][1]]
    if out["answer"] is not None and len(demos) >= 2:
        hits = 0
        for i in range(len(demos)):
            rest = demos[:i] + demos[i + 1:]
            p = _solve(rest, [demos[i][0]], budget / 2)
            if p and p[0] and [list(r) for r in p[0][0]] == [list(r) for r in demos[i][1]]:
                hits += 1
        out["lodo"] = (hits, len(demos))
    out["seconds"] = round(time.time() - t0, 1)
    return out
