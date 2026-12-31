"""Entity-value stories with comparisons, solved forward.

  "Shawna has 7 acorns. Sheila has 5 times as many acorns as Shawna. How many do they
   have altogether?"
  "Elsa spent twice as much as Emma, and Elizabeth spent four times as much as Elsa..."

Each clause before the question must name one entity (a capitalised name or 'the
first/second ...') and give its value either directly or relative to another named
entity ("as many as X", "more than X", "half of X's"). The question asks for one entity,
the total of all, or the difference of two. Every number must be used exactly once, every
referenced entity must be known, and the answer must be a non-negative integer; otherwise
the module refuses.
"""
import re
from fractions import Fraction

NOT_NAMES = {"If", "The", "On", "In", "At", "After", "Before", "During", "When", "Then", "How", "What", "She",
             "He", "They", "It", "Each", "Every", "There", "This", "That", "These", "Those", "A", "An", "But",
             "And", "So", "Her", "His", "Their", "Its", "Last", "Next", "This", "Today", "Yesterday", "Tomorrow",
             "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "January", "February",
             "March", "April", "May", "June", "July", "August", "September", "October", "November",
             "December", "Mr", "Mrs", "Ms", "Dr", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight",
             "Nine", "Ten", "Twenty", "In", "For", "With", "All", "Both", "Together", "Altogether", "Find",
             "Calculate", "Determine", "Since", "While", "Also", "However", "Meanwhile", "Now", "Later", "I",
             "We", "You", "My", "Our", "Your", "As", "Of", "To", "From", "By", "Half", "Twice"}
TRANSFER = {"gave", "give", "gives", "given", "received", "receives", "lost", "loses", "shared", "share", "shares",
            "ate", "eats", "spent", "spends", "took", "takes", "kept", "keeps", "passed", "left", "remaining",
            "rest", "need", "needs", "wants", "borrowed", "lent", "donated", "split", "together", "combined",
            "total", "each", "per", "every", "sold", "sells", "bought", "buys", "paid", "pays", "cost", "costs",
            "lose", "find", "found", "used", "uses", "if", "against", "between", "among", "remainder", "then"}
BAD_Q = re.compile(r"\b(each|per|every|equally|share|shared|split|percent|percentage|left|remain|remaining|end|rest|average|hours?|minutes?|seconds?|days?|weeks?|months?|years?|feet|inches|yards|miles|now|after|before|if|still|need|needs|should)\b")
TOTAL_Q = re.compile(r"\b(altogether|in total|total|combined|together|in all|all together|both|all)\b")


def _names(toks, lo, hi):
    out = []
    for i in range(lo, hi):
        t = toks[i]
        t2 = re.sub(r"'s?$", "", t)
        if t2[:1].isupper() and t2 not in NOT_NAMES and t2.isalpha() and len(t2) > 1:
            out.append((i, t2))
    return out


def solve_chain(prob):
    toks, low, sent = prob["toks"], prob["low"], prob["sent"]
    Q = prob["quants"]
    if not 2 <= len(Q) <= 6 or any(q["kind"] in ("clock", "dozen", "pair", "freq") for q in Q):
        return None
    if any(q["inq"] for q in Q):
        return None
    qs = prob["qs"]
    covered = {i for q in Q for i in q["pos"]}
    for i, w in enumerate(low):
        parts = w.split("-")
        if i not in covered and any(p in ("double", "triple", "twice", "half", "quarter", "third", "thrice", "quadruple") for p in parts):
            return None
    nsent = max(sent) + 1 if sent else 0
    vals = {}
    order = []
    used = set()
    for s in range(nsent):
        if s == qs:
            continue
        idx = [i for i in range(len(toks)) if sent[i] == s]
        if not idx:
            continue
        lo, hi = idx[0], idx[-1] + 1
        qq = [q for q in Q if q["sent"] == s]
        if not qq:
            names = _names(toks, lo, hi)
            continue
        # split the sentence into clauses at ", and" / "and" / "," boundaries that start a new name
        names = _names(toks, lo, hi)
        if not names:
            return None
        # one clause per quantity group: walk quantities left to right
        groups = []
        for q in qq:
            if groups and q["kind"] in ("mult", "frac") and groups[-1][-1]["kind"] in ("num", "word", "money") and \
                    q["pos"][0] - groups[-1][-1]["pos"][-1] <= 3 and low[groups[-1][-1]["pos"][-1] + 1] in ("more", "less", "fewer"):
                groups[-1].append(q)  # "5 more than twice"
            else:
                groups.append([q])
        for g in groups:
            a = g[0]["pos"][0]
            b = g[-1]["pos"][-1]
            clo = a
            while clo > lo and low[clo - 1] not in (",", ";"):
                clo -= 1
            chi = b
            while chi + 1 < hi and low[chi + 1] not in (",", ";", "."):
                chi += 1
            clause = low[clo:chi + 1]
            if set(clause) & TRANSFER:
                return None
            cn = [n for i, n in names if clo <= i < a]
            if len(cn) > 1 or (len(cn) == 1 and "and" in low[clo:a]):
                return None
            # the subject: last name before the quantity in this sentence
            subj = [n for i, n in names if i < a]
            if not subj:
                return None
            who = subj[-1]
            right = low[b + 1:min(hi, b + 12)]
            rnames = [n for i, n in names if i > b and i < b + 12]
            base = None
            m = None
            if len(g) == 1 and g[0]["kind"] in ("num", "word", "money") and not g[0]["pct"]:
                q = g[0]
                if right[:1] and right[0] in ("more", "less", "fewer", "older", "younger", "taller", "shorter", "longer"):
                    if "than" not in right or not rnames:
                        return None
                    ref = rnames[0]
                    sign = 1 if right[0] in ("more", "older", "taller", "longer") else -1
                    m = ("add", ref, sign * q["val"])
                else:
                    if any(w in right[:6] for w in ("as", "than", "times")):
                        return None
                    base = q["val"]
            elif len(g) == 1 and (g[0]["kind"] in ("mult", "frac") or g[0]["pct"]):
                q = g[0]
                f = q["val"] / 100 if q["pct"] else q["val"]
                if not rnames:
                    if re.search(r"\b(that|it|this)\b", " ".join(right[:6])) and order:
                        ref = order[-1]
                    else:
                        return None
                else:
                    ref = rnames[0]
                if q["pct"]:
                    if right[:1] == ["more"]:
                        m = ("mul", ref, 1 + f)
                    elif right[:1] in (["less"], ["fewer"]):
                        m = ("mul", ref, 1 - f)
                    elif right[:1] == ["of"]:
                        m = ("mul", ref, f)
                    else:
                        return None
                else:
                    if not ({"as", "of"} & set(right[:5])) or right[:1] in (["more"], ["less"], ["fewer"]):
                        return None
                    m = ("mul", ref, f)
            elif len(g) == 2:
                n, k = g
                ref = rnames[0] if rnames else None
                if ref is None:
                    return None
                sign = 1 if low[n["pos"][-1] + 1] == "more" else -1
                m = ("lin", ref, k["val"], sign * n["val"])
            else:
                return None
            if base is not None:
                v = Fraction(base)
            else:
                kind, ref, *args = m
                if ref not in vals:
                    return None
                r = vals[ref]
                v = r * args[0] if kind == "mul" else (r + args[0] if kind == "add" else r * args[0] + args[1])
            if who in vals or v < 0:
                return None
            vals[who] = v
            order.append(who)
            for q in g:
                used.add(id(q))
    if len(used) != len(Q) or len(vals) < 2:
        return None
    # question
    qlo = prob["qstart"]
    qtoks = toks[qlo:]
    qtext = " ".join(low[qlo:])
    if BAD_Q.search(qtext):
        return None
    clss = {q.get("cls") for q in Q if not q["scalar"]}
    if len(clss) > 1:
        return None
    qn = [n for _, n in _names(toks, qlo, len(toks)) if n in vals]
    if re.search(r"\bhow (many|much) (more|less|fewer)\b", qtext) or "difference" in qtext:
        if len(qn) != 2:
            return None
        ans = vals[qn[0]] - vals[qn[1]]
        if ans < 0 and "difference" in qtext:
            ans = -ans
    elif TOTAL_Q.search(qtext) or re.search(r"\b(they|them)\b", qtext):
        if qn and len(qn) != len(vals):
            if len(qn) >= 2 and re.search(r"\band\b", qtext):
                ans = sum(vals[n] for n in qn)
            else:
                return None
        else:
            ans = sum(vals.values())
    else:
        if len(qn) != 1:
            return None
        ans = vals[qn[0]]
    if ans.denominator != 1 or ans < 0:
        return None
    return ans
