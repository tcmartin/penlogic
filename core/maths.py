"""Word problems on the shared verifier: several independent readings of the quantities, answered only where they
agree (CORE.md 2.5).

Routes, all reading the same problem text into quantities:
  - the step search (ws/worker_stepper.py): parts/math's learned step model proposes (a, b, op) programs over the
    problem's quantities, the reranker with perturbation-plausibility features weighs the finished programs;
  - parts/math's readers: freeze-4 (parse plus verified plan), its run on the structure layer's canonical rewrite,
    the structure roleform, frameform2 (frames to equations).
A reader's value that equals the step search's top answer, or two readers that agree, is the evidence; a lone
route never answers (on GSM8K dev-check the step search's top answer is right 12% of the time).
Measured on GSM8K dev-check (parts/math/gsm2/results, 1,490 problems, freeze-7 ranker): step search + a reader
18 right / 3 wrong; two readers 8 / 0. Readers were built looking at dev-check, so these are optimistic.
"""
import re
from fractions import Fraction

from . import decide

QUESTION = re.compile(r"\b(?:how (?:many|much|long|far|old|tall|fast)|what (?:is|was|will|does|do) (?:the )?(?:total|sum|"
                      r"difference|cost|price|change|amount|number|average)|how much (?:change|money|more|less))\b", re.I)


def is_problem(text):
    nums = re.findall(r"\d+(?:\.\d+)?", text)
    return len(nums) >= 2 and bool(QUESTION.search(text)) and len(text) < 1500


def _eq(a, b):
    try:
        return a is not None and b is not None and Fraction(str(a)) == Fraction(str(b))
    except (ValueError, ZeroDivisionError):
        return False


def answer(text):
    """(reply, info) or None."""
    if not is_problem(text):
        return None
    from ws import workers
    w = workers.get("stepper")
    s = w._call("solve", timeout=180, question=text)
    r = w._call("readers", timeout=300, question=text)
    top = (s.get("answers") or [[None, None]])[0][1]
    vals = {k: v for k, v in r.items() if k in ("f4", "f4c", "role", "ff2") and v is not None}
    agree = sorted(k for k, v in vals.items() if _eq(v, top))
    pairs = [(a, b) for i, a in enumerate(sorted(vals)) for b in sorted(vals)[i + 1:] if _eq(vals[a], vals[b])]
    info = {"route": "core:math", "evidence": {"top": top, "readers": vals, "agree": agree, "pairs": pairs,
                                               "error": s.get("error") or r.get("error")}}
    ans = None
    if agree and decide.answer("math:stepper+reader", 0.85):
        ans = top
        info["evidence"]["pattern"] = "math:stepper+reader"
    elif pairs and decide.answer("math:readers", 0.9):
        ans = vals[pairs[0][0]]
        info["evidence"]["pattern"] = "math:readers"
    if ans is None:
        return None, info
    v = Fraction(str(ans))
    out = str(v.numerator) if v.denominator == 1 else f"{float(v):g}"
    return out + ".", info
