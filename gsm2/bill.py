"""Bills: unit-rate charges times measured amounts, plus fixed charges.

  "The mechanic charges $75 an hour. The work takes 2 hours. The part cost $150.
   How much did he pay?"                                   -> 75 * 2 + 150
  "She pays $4 per watt for 300 watts, plus a $150 late fee." -> 4 * 300 + 150

Every money rate ($ per hour, per pound, ...) must find exactly one amount in the same
unit; every other number must be a fixed money charge. The question must ask what is
paid or spent in total. Anything else refuses.
"""
import re
from fractions import Fraction

PAYQ = re.compile(r"\bhow much (money )?(did|does|will|would|do|is|was) .*\b(pay|paid|spend|spent|cost|charge|owe)\b|\btotal (cost|bill|amount|charge)\b|\bhow much (is|was|will be) (the|his|her|their) (bill|total)\b")


def solve_bill(prob):
    Q = prob["quants"]
    low = prob["low"]
    if not 2 <= len(Q) <= 5 or any(q["scalar"] or q["pct"] or q["inq"] or q["kind"] in ("clock", "freq") for q in Q):
        return None
    qtext = " ".join(low[prob["qstart"]:])
    if not PAYQ.search(qtext) or re.search(r"\b(each|per|every|left|change|more|less|save|profit|average|week|month|year|day)\b", qtext):
        return None
    body = " ".join(low[:prob["qstart"]])
    if re.search(r"\b(discount|off|coupon|sells?|sold|profit|earns?|earned|makes|split|share|instead|each|every|other|refund|returned|saves?|saved|than|times|twice|half|if|already|left|budget|has \$|had \$)\b", body):
        return None
    rates = [q for q in Q if q["noun"] == "$" and q.get("den_cls")]
    if not rates:
        return None
    used = set()
    total = Fraction(0)
    for r in rates:
        amt = [q for q in Q if q is not r and q.get("cls") == r["den_cls"] and not q.get("den_cls") and id(q) not in used]
        if len(amt) != 1:
            return None
        used.add(id(amt[0]))
        used.add(id(r))
        total += r["val"] * amt[0]["val"]
    for q in Q:
        if id(q) in used:
            continue
        if q["noun"] != "$" or q.get("den"):
            return None
        total += q["val"]
    if total.denominator != 1:
        return None
    return total
