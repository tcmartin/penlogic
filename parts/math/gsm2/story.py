"""One stock that changes: a start amount, then gains and losses, then "how many now?".

  "Abie had 20 bags of chips. She gave 4 bags to her friend and bought another 6 bags of
   chips. How many bags of chips does Abie have in the end?"  -> 20 - 4 + 6

All numbers must count the same thing (or leave the noun out), the first must be the
start amount, and each later number must have exactly one kind of verb before it in its
clause: a gain (buy, get, find, receive, ...) or a loss (give, sell, eat, use, ...).
The question must ask for what is there now. Anything else refuses.
"""
import re
from fractions import Fraction

from solver import POS_VERBS, NEG_VERBS, clause_span

GAIN = {w for w in POS_VERBS if " " not in w} - {"and", "also", "more", "another", "additional", "extra", "makes",
                                                    "made", "make", "plus", "rise", "rises", "rose", "returned"}
LOSS = {w for w in NEG_VERBS if " " not in w} - {"left", "not", "except", "without", "less", "fewer", "lower",
                                                    "cheaper", "shorter", "younger", "cost", "costs", "away",
                                                    "off", "discount", "returned", "return", "returns", "share",
                                                    "shares", "shared", "owes", "owe"}
ACQUIRE = {"buy", "buys", "bought", "take", "takes", "took", "pick", "picks", "picked", "get", "gets", "got",
           "receive", "receives", "received", "collect", "collects", "collected", "catch", "catches", "caught"}
START = re.compile(r"\b(has|had|have|is|was|are|were|starts? with|started with|there (are|were|is|was)|collected|bought|owns|owned|saved|picked|baked|made|caught|got|received|found)\b")
NOWQ = re.compile(r"\b(left|now|remain|remaining|remains|in the end|end up|ends up|ended up|at the end|still|finally|altogether now)\b|\bhow many [a-z ]*(does|did|do|will) [a-z]+ (have|own|keep)\b")
BADQ = re.compile(r"\b(each|per|every|total|altogether|combined|more|less|fewer|than|percent|average|times|twice|half|both|they|together)\b")


def solve_story(prob):
    Q = prob["quants"]
    low = prob["low"]
    if not 3 <= len(Q) <= 6:
        return None
    if any(q["kind"] in ("clock", "freq", "money", "mult") or q["inq"] for q in Q) or Q[0]["scalar"] or Q[0]["pct"]:
        return None
    nouns = {q["noun"] for q in Q if not q.get("elided") and not q["scalar"] and not q["pct"]}
    if len(nouns) != 1 or None in nouns:
        return None
    qtext = " ".join(low[prob["qstart"]:])
    if not NOWQ.search(qtext) or BADQ.search(qtext):
        return None
    if not any(n in qtext.split() or n + "s" in qtext.split() or n + "es" in qtext.split() for n in nouns):
        return None
    body = " ".join(low[:prob["qstart"]])
    if re.search(r"\b(each|per|every|times|twice|than|as many|as much|if|instead|would|could|wants?|needs?|plans?)\b", body):
        return None
    first = Q[0]
    a = first["pos"][0]
    lo, _ = clause_span(prob, a, first["pos"][-1])
    if not START.search(" ".join(low[lo:a])):
        return None
    total = Fraction(first["val"])
    impersonal = bool(re.search(r"\bthere (are|were|is|was)\b", " ".join(low[lo:a])))
    for q in Q[1:]:
        a = q["pos"][0]
        lo, _ = clause_span(prob, a, q["pos"][-1])
        win = low[max(lo, a - 7):a]
        g = any(w in GAIN for w in win)
        l = any(w in LOSS for w in win)
        if impersonal and any(w in ACQUIRE for w in win):
            # "There are 35 bottles on the shelf. Jason buys 5": others taking from the stock
            g, l = False, True
        if g == l:
            return None
        if q["scalar"] or q["pct"]:
            f = q["val"] / 100 if q["pct"] else q["val"]
            nxt = low[q["pos"][-1] + 1:q["pos"][-1] + 3]
            if not l or "of" not in nxt or not 0 < f < 1:
                return None
            total -= total * f
        else:
            total += q["val"] if g else -q["val"]
        if total < 0:
            return None
    if total.denominator != 1:
        return None
    return total
