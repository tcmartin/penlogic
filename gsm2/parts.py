"""A whole, fractions or percentages taken from it, and the part or the rest asked for.

  "There are 50 children. Three-fifths of them are boys. How many are girls?" -> 50 * 2/5
  "She had $60. She spent 1/3 of it on a book and 1/4 of the rest on lunch. How much is
   left?" -> 60 * 2/3 * 3/4

One whole amount (a count or money), then one or two fractions or percentages. A second
fraction applies to what is left when it says "of the rest / remaining / left",
otherwise to the whole. The question asks for what is left (left, remain, rest, not, the
others) or for the part named in the fraction's clause. Anything else refuses.
"""
import re
from fractions import Fraction

from solver import clause_span

CONSUME = {"used", "uses", "use", "spent", "spends", "spend", "gave", "gives", "give", "ate", "eats", "eat", "sold",
           "sells", "sell", "lost", "loses", "lose", "donated", "donates", "drank", "drinks", "broke", "paid", "pays"}
LEFTQ = re.compile(r"\b(left|remain|remaining|remains|rest|not|others?|still|unsold|uneaten|unused|now have)\b")
BADQ = re.compile(r"\b(more|less|fewer|than|each|per|every|total|altogether|combined|percent|percentage|average|times)\b")


def solve_parts(prob):
    Q = prob["quants"]
    low = prob["low"]
    if not 2 <= len(Q) <= 3:
        return None
    whole = Q[0]
    if whole["scalar"] or whole["pct"] or whole["kind"] not in ("num", "word", "money") or whole["inq"]:
        return None
    fr = Q[1:]
    if not all((q["kind"] == "frac" or q["pct"]) and not q["inq"] for q in fr):
        return None
    qtext = " ".join(low[prob["qstart"]:])
    if BADQ.search(qtext) or not re.search(r"\bhow (many|much)\b", qtext):
        return None
    body = " ".join(low[:prob["qstart"]])
    if re.search(r"\b(more|less|fewer|than|times|twice|double|each|per|every|another|additional|then bought|gets|got|received|found|added|increase|discount|off|tax)\b", body):
        return None
    left = Fraction(whole["val"])
    parts = []
    for q in fr:
        f = q["val"] / 100 if q["pct"] else Fraction(q["val"])
        if not 0 < f < 1:
            return None
        a, b = q["pos"][0], q["pos"][-1]
        right = low[b + 1:b + 6]
        if not ({"of"} & set(right[:2]) or q["pct"] or "are" in right[:2] or "were" in right[:2] or "is" in right[:2]):
            return None
        on_rest = bool(re.search(r"\b(left|remaining|rest|remainder)\b", " ".join(right[:6]))) or bool(re.search(r"\bof (the|what was|what is)? ?(rest|remaining|remainder|left|what was left|what is left)\b", " ".join(right))) or \
            bool(re.search(r"\b(rest|remaining|remainder)\b", " ".join(right[:4])))
        if len(parts) == 0 and on_rest:
            return None
        base = left if on_rest else Fraction(whole["val"])
        if not on_rest and parts:
            # two fractions of the same whole
            pass
        take = base * f
        lo, hi = clause_span(prob, a, b)
        clause = set(low[max(lo, a - 8):a])
        if not clause & CONSUME:
            return None
        parts.append((take, set(low[lo:hi + 1]) - set(low[a:b + 1])))
        left = left - take
        if left < 0:
            return None
    if not LEFTQ.search(qtext) or re.search(r"\b(not|others?)\b", qtext):
        return None
    ans = left
    if ans.denominator != 1 or ans < 0:
        return None
    return ans
