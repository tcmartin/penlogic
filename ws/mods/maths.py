"""Maths as operations: word problems (penlogic-math GSM solver) and expressions or equations
(MATH handlers plus a plain-English expression reader), both in a worker process."""
import os, re
from flow import Fail
from ws.core import op
from ws import workers

STRICT = os.environ.get("WS_GSM_STRICT", "1") == "1"   # keep the solver's own abstention threshold


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def asks_problem(ws, phrase):
    q = ws.problem_question or ""
    p = norm(phrase)
    return bool(p == norm(q) or (q and p and p in norm(q) and len(p) > 12)
                or re.fullmatch(r"(?:the )?(?:answer|result|solution) (?:to|of) the (?:word )?problem", p))


@op("math.word_problem", ins=("problem",), out="number",
    cues="many much answer problem left total cost spend spent have has altogether keep")
def word_problem(ws, phrase):
    if not asks_problem(ws, phrase):
        return None
    key = ("wp", ws.inputs["problem"])
    if key not in ws.cache:
        ws.cache[key] = workers.get("math").call("word_problem", text=ws.inputs["problem"], strict=STRICT)
    r = ws.cache[key]
    ws.trace.append(("maths", "word_problem", r))
    if r.get("value") is None:
        raise Fail("word problem not solved")
    return r["value"]


@op("math.word_problem_guess", ins=("problem",), out="number",
    cues="many much answer problem left total cost spend spent have has altogether keep")
def word_problem_guess(ws, phrase):
    """The solver's best expression even below its confidence threshold: a guess, tried after the strict op."""
    if not asks_problem(ws, phrase):
        return None
    key = ("wpg", ws.inputs["problem"])
    if key not in ws.cache:
        ws.cache[key] = workers.get("math").call("word_problem", text=ws.inputs["problem"], strict=False)
    r = ws.cache[key]
    ws.trace.append(("maths", "word_problem_guess", r))
    if r.get("value") is None:
        raise Fail("word problem not solved")
    return r["value"]


MATHY = re.compile(r"\d\s*[a-z]\b|=|\^|%|\bsquared\b|\bcubed\b|\bsolve\b|\bcompute\b|\bevaluate\b|\bcalculate\b|"
                   r"\bdivisors?\b|\bcommon (?:divisor|multiple|factor)\b|\bremainder\b|\bproduct of\b|\bfactorial\b|"
                   r"\bprime\b|\bmodulo\b|\bsquare root\b|\b(?:lcm|gcd|hcf|gcf)\b|[-+*/]\s*\(?\d", re.I)


@op("math.expression", ins=("text",), out="number",
    cues="solve compute evaluate calculate equation divisor divisors common multiple remainder squared cubed product percent x")
def expression(ws, phrase):
    if not re.search(r"\d", phrase) or not MATHY.search(phrase):
        return None
    key = ("ex", phrase)
    if key not in ws.cache:
        ws.cache[key] = workers.get("math").call("expression", text=phrase)
    r = ws.cache[key]
    ws.trace.append(("maths", "expression", r))
    if r.get("value") is None:
        raise Fail("expression not solved")
    if r.get("var"):
        ws.names[r["var"]] = r["value"]
    return r["value"]
