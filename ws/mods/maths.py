"""Maths as operations: word problems (penlogic-math GSM solver) and expressions or equations
(MATH handlers plus a plain-English expression reader), both in a worker process."""
import os, re
from flow import Fail
from ws.core import op
from ws import workers


def bump(ws, k, n=1):
    ws.stats[k] = ws.stats.get(k, 0) + n

STRICT = os.environ.get("WS_GSM_STRICT", "1") == "1"   # keep the solver's own abstention threshold


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def asks_problem(ws, phrase):
    q = ws.problem_question or ""
    p = norm(phrase)
    return bool(p == norm(q) or (q and p and p in norm(q) and len(p) > 12)
                or re.fullmatch(r"(?:the )?(?:answer|result|solution) (?:to|of) the (?:word )?problem", p))


def grounded(ws):
    """The word problem with references to the inputs replaced by what the board holds (ws/board.py)."""
    if "grounded" not in ws.cache:
        from ws.board import ground
        t, n = ground(ws, ws.inputs["problem"])
        if n:
            ws.trace.append(("ground", ws.inputs["problem"], t))
            ws.stats["ground"] = ws.stats.get("ground", 0) + n
        ws.cache["grounded"] = t
    return ws.cache["grounded"]


@op("math.word_problem", ins=("problem",), out="number",
    cues="many much answer problem left total cost spend spent have has altogether keep")
def word_problem(ws, phrase):
    if not asks_problem(ws, phrase):
        return None
    text = grounded(ws)
    key = ("wp", text)
    if key not in ws.cache:
        ws.cache[key] = workers.get("math").call("word_problem", text=text, strict=STRICT)
    r = ws.cache[key]
    ws.trace.append(("maths", "word_problem", r))
    bump(ws, "math_strict")
    if r.get("value") is None:
        r = canonical_retry(ws, text)
    if r is None or r.get("value") is None:
        raise Fail("word problem not solved")
    return r["value"]


def canonical_retry(ws, text):
    """The structure layer's canonical rewording (nonneural-structure, frames -> 'Jo gave 3 apples to Kim.'),
    solved with the strict solver; None unless the rewording changed something and the solver answered."""
    from ws.settings import off
    if off("structure"):
        return None
    c = workers.get("struct").call("canonical", timeout=60, text=text)
    t = c.get("text")
    if not t or t.strip() == text.strip():
        return None
    ws.stats["structure"] = ws.stats.get("structure", 0) + 1
    r = workers.get("math").call("word_problem", text=t, strict=STRICT)
    ws.trace.append(("structure", "canonical", {"text": t, "value": r.get("value")}))
    return r if r.get("value") is not None else None


@op("math.word_problem_guess", ins=("problem",), out="number",
    cues="many much answer problem left total cost spend spent have has altogether keep")
def word_problem_guess(ws, phrase):
    """Below the solver's confidence threshold: among its ranked answers, take the best one whose
    expression uses the operations the wording signals ("each" -> *, "ate"/"left" -> -, ...)."""
    if not asks_problem(ws, phrase):
        return None
    text = grounded(ws)
    key = ("wpg", text)
    if key not in ws.cache:
        ws.cache[key] = workers.get("math").call("word_problem_ranked", text=text)
    ranked = ws.cache[key].get("ranked") or []
    if not ranked:
        raise Fail("word problem not solved")
    want = {sym for sym, pat in CUES.items() if re.search(pat, ws.inputs["problem"], re.I)}
    best = max(enumerate(ranked), key=lambda ir: (len(want & set(re.findall(r"[-+*/]", ir[1]["expr"]))), -ir[0]))[1]
    ws.trace.append(("maths", "word_problem_guess", {"want": sorted(want), "chosen": best, "top": ranked[0]}))
    bump(ws, "math_guess")
    return best["value"]


CUES = {"-": r"\b(?:ate|eats?|eaten|gave|gives?|sold|sells?|lost|loses?|left|remain(?:s|ing)?|used|uses?|broke|took|takes|fewer|less|minus|rest)\b",
        "*": r"\b(?:each|per|every|rows? of|groups? of|packs? of|bags? of|boxes? of|times|twice|dozens?)\b",
        "+": r"\b(?:more|finds?|found|another|altogether|in total|plus|both|together|combined)\b",
        "/": r"\b(?:half|halves|split|shares?|shared|equally|divided|among|average)\b"}


MATHY = re.compile(r"\d\s*[a-z]\b|=|\^|%|\bsquared\b|\bcubed\b|\bsolve\b|\bcompute\b|\bevaluate\b|\bcalculate\b|"
                   r"\bdivisors?\b|\bcommon (?:divisor|multiple|factor)\b|\bremainder\b|\bproduct of\b|\bfactorial\b|"
                   r"\bprime\b|\bmodulo\b|\bsquare root\b|\b(?:lcm|gcd|hcf|gcf)\b|\bpower of\b|[-+*/]\s*\(?\d", re.I)


@op("math.expression", ins=("text",), out="number",
    cues="solve compute evaluate calculate equation divisor divisors common multiple remainder squared cubed product percent x")
def expression(ws, phrase):
    if not re.search(r"\d", phrase) or not MATHY.search(phrase):
        return None
    for var, val in ws.names.items():                   # bound names ("call that n") become their values
        if len(var) == 1 and isinstance(val, (int, float)) and re.search(r"(?<![a-z])" + var + r"(?![a-z])", phrase):
            free = set(re.findall(r"(?<![a-z])([a-z])(?![a-z])", phrase.lower())) - {var, "a"}
            if free or "=" not in phrase:
                phrase = re.sub(r"(?<![a-zA-Z])" + var + r"(?![a-zA-Z])", f"({val})", phrase)
    key = ("ex", phrase)
    if key not in ws.cache:
        ws.cache[key] = workers.get("math").call("expression", text=phrase)
    r = ws.cache[key]
    ws.trace.append(("maths", "expression", r))
    bump(ws, "math_expr")
    if r.get("value") is None:
        raise Fail("expression not solved")
    if r.get("var"):
        ws.names[r["var"]] = r["value"]
    return r["value"]
