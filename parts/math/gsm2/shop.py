"""Shopping lists: counts times unit prices, plus single-priced items, maybe a budget.

  "He buys 5 shirts at $10 each, 2 hats for $4 each and a $15 belt. How much does he spend?"
  "... He pays with a $100 bill. How much change does he get?"

Every number must be either a count followed by its unit price, a price of one item, or
the budget. The question must ask for the total cost (spend, cost, pay, total) or what is
left of the budget (change, left, remain). Anything else refuses.
"""
import re
from fractions import Fraction

BUDGET = re.compile(r"\b(pays? with|paid with|has|had|have|budget|bill|brought|started with|gave the|gives the|hands|handed|saved|wallet|allowance|gave (her|him|them)|gives (her|him|them)|received|got|was given|were given)\b")
PER = ("each", "per", "apiece", "a", "an", "every")
SPENDQ = re.compile(r"\bhow much (money )?(did|does|will|would|do|is|was|are|were) .*\b(spend|spent|cost|costs|pay|paid|total|owe)\b|\bhow much (money )?(did|does|will|would) [a-z]+ (spend|pay)\b|\btotal cost\b|\bhow much (did|does|will) (it|they|everything|all) cost\b")
LEFTQ = re.compile(r"\b(change|left|remain|remaining|still have|rest)\b")


def solve_shop(prob):
    Q = prob["quants"]
    low = prob["low"]
    if not 2 <= len(Q) <= 9:
        return None
    if any(q["pct"] or q["scalar"] or q["kind"] in ("clock", "freq") for q in Q):
        return None
    if any(q["inq"] for q in Q):
        return None
    qtext = " ".join(low[prob["qstart"]:])
    if re.search(r"\b(each|per|every|average|percent|discount|tax|tip|profit|more|less|week|month|year|day|hour)\b", qtext):
        return None
    body = " ".join(low[:prob["qstart"]])
    body = re.sub(r"\b(gave|gives|was given|were given|received|got) (her|him|them)? ?\$", "budget $", body)
    if re.search(r"\b(total|discount|coupon|sells?|sold|profit|revenue|gave|gives|kept|rest|other|only|savings|refund|returned|return|back|net|earn|earns|earned|makes|made|split|share|instead|off|sale|tax|tip|fee|saves?|saved|lost|needs?|wants?|costs? him|every|week|month|day|hour|year)\b", body):
        return None
    left = bool(LEFTQ.search(qtext))
    spend = bool(SPENDQ.search(qtext))
    if left == spend:
        return None
    total = Fraction(0)
    budget = None
    i = 0
    n = len(Q)
    used = 0
    while i < n:
        q = Q[i]
        b = q["pos"][-1]
        a = q["pos"][0]
        clause = low[max(0, a - 6):a]
        if q["noun"] == "$":
            after = low[b + 1:b + 3]
            if BUDGET.search(" ".join(clause)) and not (after[:1] and after[0] in PER):
                if budget is not None:
                    return None
                budget = q["val"]
            else:
                # a single item priced q, e.g. "a $43 shirt" / "a shirt for $43"
                if after[:1] and after[0] in ("each", "per", "apiece"):
                    return None
                if not re.search(r"\b(buys?|bought|purchases?|purchased|orders?|ordered|gets|got|picks?|picked|chooses|chose|rents?|rented|pays? for|paid for)\b|\ba \$", " ".join(low[max(0, a - 12):a + 1])):
                    return None
                total += q["val"]
            used += 1
            i += 1
            continue
        # a count; the next quantity must be its unit price in the same sentence
        if q["cls"] is not None or i + 1 >= n:
            return None
        p = Q[i + 1]
        if p["noun"] != "$" or p["sent"] != q["sent"] or p["pos"][0] - b > 10:
            return None
        pb = p["pos"][-1]
        between = low[b + 1:p["pos"][0]]
        after = low[pb + 1:pb + 3]
        btxt = " ".join(between)
        btxt = re.sub(r", each of (which|them) (cost|costs|costing|is|was|were)$", " each", btxt)
        between = btxt.split()
        if any(w in between for w in (",", "and", ";")):
            return None
        each = (after[:1] and after[0] in ("each", "apiece")) or (after[:1] and after[0] in ("per", "a", "an")) or \
            "at" in between[-2:] or "each" in between
        if not each:
            return None
        total += q["val"] * p["val"]
        used += 2
        i += 2
    if used != n:
        return None
    if left:
        if budget is None or budget < total:
            return None
        ans = budget - total
    else:
        if budget is not None:
            return None
        ans = total
    if (ans * 100).denominator != 1 or ans.denominator != 1:
        return None
    return ans
