"""GSM8K solver: typed quantities, unit-checked plan search, learned ranking, refusal.

1. quant.py pulls quantities out of the text and types them: a strict unit
   (money, time, length, weight, volume; counted nouns are left free) and an
   optional 'per' denominator, so "$12 an hour" is $/hour.
2. Modifiers (twice, half, 3 times, 25%, 2/5) and comparison numbers
   ("5 more than") also become derived values bound to a referent quantity,
   which may then be used again (that is how "half as many as" reuses a number).
3. A bottom-up search over subsets builds expressions. Addition needs equal
   units, products and quotients combine units, conversion constants (60 min/h,
   7 days/week, ...) are offered only when both units occur. Every text
   quantity must be used; the result must have the unit the question asks for
   and be a non-negative integer.
4. A linear model, learned from dev-train final answers, ranks the plans.
   The solver answers only when the best value beats every other value by a
   margin; otherwise it refuses.
"""
import math
import re
from collections import defaultdict
from fractions import Fraction

from quant import (CONVERSIONS, STRICT, TIME, extract, stem, type_quantities, unit_class)

import os

# switches for mechanisms added after the first trained model (GSM2_OPTS=kconsts,drop1,bigK)
OPTS = set(x for x in os.environ.get("GSM2_OPTS", "").split(",") if x)

# ---------------------------------------------------------------------------
# question target


def question_target(prob):
    low = prob["low"]
    qi = [i for i in range(len(low)) if prob["sent"][i] == prob["qs"]]
    qw = [low[i] for i in qi]
    text = " ".join(qw)
    # the asked clause starts at the question word, if any
    m = re.search(r"\b(how many|how much|how long|how far|how old|how fast|what is|what was|what's|what will|what percentage|what percent|find|calculate|determine)\b", text)
    t = text[m.start():] if m else text
    target = {"dims": None, "noun": None, "per": None, "pct": False}
    m_in = re.search(r"\bin (square |cubic )?([a-z]+)\s*(\?|$|,)", text)
    if m_in and unit_class(stem(m_in.group(2))) and "kunits" in OPTS:
        cls = unit_class(stem(m_in.group(2)))
        target["dims"] = ((cls, 2 if m_in.group(1) == "square " else 1),)
        return target
    if re.search(r"\b(percent|percentage)\b", t):
        target["pct"] = True
        target["dims"] = ()
        return target
    mm = re.match(r"how many ((?:[a-z-]+ ){0,3}?)([a-z-]+)\b", t)
    if mm:
        words = (mm.group(1) + mm.group(2)).split()
        for w in words:
            if w in ("more", "fewer", "less", "total", "of", "the", "additional", "extra", "different", "times"):
                continue
            target["noun"] = stem(w)
            break
        cls = unit_class(target["noun"])
        target["dims"] = ((cls, 1),) if cls else ()
        if target["noun"] in ("dollar", "buck"):
            target["dims"] = (("$", 1),)
    elif t.startswith("how much"):
        rest = t[8:].split()
        nxt = rest[0] if rest else ""
        if nxt in ("money", "more", "less", "does", "did", "do", "will", "would", "is", "was", "are", "were",
                   "has", "had", "change", "can", "should", "in", "profit", "it", "of", "they", "he", "she", "per",
                   "each", "total", "extra", "cash"):
            target["dims"] = (("$", 1),)
            if re.search(r"\b(weigh|weight|heavy|pounds?|ounces?|kilograms?|kg|grams?|tall|long|far|time|water|milk|juice|gas|gallons?|liters?|cups?|fabric|paint|flour|sugar|food|wood)\b", t) and \
                    not re.search(r"\b(money|cost|pay|spend|spent|earn|make|save|charge|worth|profit|owe|price|dollars?|\$)\b", t):
                cls = None
                for w in t.split():
                    c = unit_class(stem(w))
                    if c and c != "$":
                        cls = c
                        break
                target["dims"] = ((cls, 1),) if cls else None
        else:
            cls = unit_class(stem(nxt))
            target["noun"] = stem(nxt)
            target["dims"] = ((cls, 1),) if cls else None
    elif t.startswith("how long"):
        cls = None
        for w in t.split():
            c = unit_class(stem(w))
            if c and c in TIME.values():
                cls = c
        target["dims"] = ((cls, 1),) if cls else None
        target["noun"] = "time?"
    elif t.startswith("how old"):
        target["dims"] = (("year", 1),)
    elif re.search(r"\b(cost|price|money|spend|spent|pay|paid|earn|profit|revenue|amount of money|dollars|budget|bill|income|salary|savings|change)\b", t):
        target["dims"] = (("$", 1),)
    elif "kunits" in OPTS and re.search(r"\bnumber of\b", t):
        target["dims"] = ()
    target["cnt"] = 1 if (target["noun"] and not unit_class(target["noun"]) and target["dims"] == ()) else 0
    if re.search(r"\b(each|per|every) (friend|person|student|child|kid|member|guest|player|one|of them|team|group|box|bag|class|table|row)\b", t):
        target["cnt"] -= 1
    for w in ("per", "each", "every", "a", "an"):
        mm = re.search(r"\b%s ([a-z]+)\b" % w, t)
        if mm and w in ("per", "every", "each", "a", "an"):
            c = unit_class(stem(mm.group(1)))
            if c and c != "$" and target["dims"] is not None and (c, 1) not in target["dims"]:
                if w in ("a", "an") and c not in TIME.values():
                    continue
                target["per"] = c
                target["dims"] = tuple(sorted(dict(target["dims"] + ((c, -1),)).items()))
                break
    return target


# ---------------------------------------------------------------------------
# values
# ---------------------------------------------------------------------------
# values

def dims_of(cls, den_cls):
    d = {}
    if cls:
        d[cls] = d.get(cls, 0) + 1
    if den_cls:
        d[den_cls] = d.get(den_cls, 0) - 1
    return tuple(sorted((k, v) for k, v in d.items() if v))


def dmul(a, b, sign=1):
    d = dict(a)
    for k, v in b:
        d[k] = d.get(k, 0) + sign * v
    return tuple(sorted((k, v) for k, v in d.items() if v))


TIME_U = set(TIME.values())


def dsig(d):
    """Coarse unit signature for features: $ , T(ime), L, W, V, 1."""
    if not d:
        return "1"
    out = []
    for k, v in d:
        c = "$" if k in ("$", "cent") else ("T" if k in TIME_U else ("L" if STRICT_CLASS.get(k) == "len" else "U"))
        out.append(c + ("" if v == 1 else str(v)))
    return ".".join(sorted(out))


class Leaf:
    __slots__ = ("val", "dims", "consumed", "covered", "mod", "desc", "feats", "tree", "src", "pos", "sent", "score", "noun", "pol", "cnt")

    def __init__(self, val, dims, consumed, covered, mod, desc, feats, tree, src, pos, sent):
        self.val, self.dims, self.consumed, self.covered, self.mod = val, dims, consumed, covered, mod
        self.desc, self.feats, self.tree, self.src, self.pos, self.sent = desc, feats, tree, src, pos, sent
        self.score = 0.0
        self.noun = None
        self.pol = "0"
        self.cnt = 0


CUE_WORDS = {"more", "less", "fewer", "than", "as", "times", "of", "off", "discount", "each", "per", "every",
             "left", "remain", "remaining", "rest", "total", "spent", "spend", "gave", "give", "gives", "lost",
             "lose", "sold", "sell", "sells", "bought", "buy", "buys", "earn", "earns", "earned", "cost", "costs",
             "ate", "eat", "eats", "use", "used", "uses", "need", "needs", "save", "saved", "pay", "paid", "pays",
             "increase", "increased", "decrease", "decreased", "tax", "tip", "interest", "profit", "share",
             "split", "divide", "divided", "equally", "among", "between", "another", "additional", "extra",
             "remainder", "away", "back", "older", "younger", "after", "before", "already", "still", "only",
             "half", "twice", "double", "triple", "takes", "took", "found", "received", "receives", "get", "gets",
             "got", "makes", "made", "make", "add", "added", "adds", "loses", "broke", "broken", "donated",
             "won", "win", "wins", "rate", "average", "next", "last", "first", "second", "third", "both",
             "all", "altogether", "together", "combined", "difference", "much", "many", "now", "originally",
             "if", "for", "with", "in", "a", "an", "and", "has", "had", "have", "is", "are", "was", "were",
             "will", "would", "but", "then", "same", "instead", "price", "worth", "charge", "charges", "returned",
             "spends", "eaten", "sold", "into", "out", "fill", "full", "capacity", "costing", "weighs", "long",
             "far", "fast", "speed", "miles", "hours", "minutes", "days", "weeks", "years", "months", "plus",
             "minus", "skipped", "skip", "deleted", "removed", "broke", "died", "missed", "fell", "kept", "keeps",
             "sum", "fee", "flat", "discount", "sale", "saves", "deposit", "withdraw", "owes", "borrowed", "lent",
             "loaned", "donates", "collected", "picked", "planted", "grew", "caught", "baked", "cooked", "read",
             "wrote", "ran", "walked", "drove", "traveled", "flew", "swam", "jumped", "lifted", "scored", "invited",
             "joined", "arrived", "came", "went", "stayed", "split", "shares", "shared", "distributed", "packed",
             "filled", "poured", "drank", "drinks", "wants", "want", "needs", "already", "yet", "remaining", "more"}


def clause_span(prob, a, b):
    low, sent = prob["low"], prob["sent"]
    s = sent[a]
    lo = a
    while lo > 0 and sent[lo - 1] == s and low[lo - 1] not in (",", ";"):
        lo -= 1
    hi = b
    while hi + 1 < len(low) and sent[hi + 1] == s and low[hi + 1] not in (",", ";", ".", "?", "!"):
        hi += 1
    return lo, hi


def ctx_feats(prob, q, tag):
    low = prob["low"]
    a, b = q["pos"][0], q["pos"][-1]
    f = []
    for k in range(max(0, a - 3), a):
        f.append("%sL:%s" % (tag, stem(low[k])))
    for k in range(b + 1, min(len(low), b + 3)):
        f.append("%sR:%s" % (tag, stem(low[k])))
    lo, hi = clause_span(prob, a, b)
    for k in range(lo, hi + 1):
        if low[k] in CUE_WORDS and not (a <= k <= b):
            f.append("%sC:%s" % (tag, low[k]))
        elif max(lo, a - 6) <= k <= min(hi, b + 6) and not (a <= k <= b) and re.match(r"[a-z]{3,}$", low[k]):
            f.append("%sW:%s" % (tag, stem(low[k])))
    if q["inq"]:
        f.append("%sinq" % tag)
    f.append("%sk:%s" % (tag, q["kind"] + ("%" if q["pct"] else "")))
    tgt = prob.get("target") or {}
    if tgt.get("noun") and q.get("noun"):
        if q["noun"] == tgt["noun"] or q.get("of_noun") == tgt["noun"]:
            f.append("%stn" % tag)
        elif q["noun"] in prob["low"][prob["qstart"]:] or stem(q["noun"]) in [stem(x) for x in prob["low"][prob["qstart"]:]]:
            f.append("%sqn" % tag)
    if q.get("den"):
        f.append("%sper" % tag)
    if q.get("elided"):
        f.append("%self" % tag)
    f.append("%spol:%s" % (tag, polarity(prob, q)))
    return f


UP_CUES = {"more", "increase", "increased", "increases", "tax", "tip", "markup", "interest", "raise", "raised",
           "higher", "longer", "taller", "bigger", "heavier", "faster", "extra", "additional", "larger", "greater",
           "grew", "grows", "rise", "rises", "rose", "gain", "gained", "profit", "inflation", "expensive", "plus",
           "commission", "bonus", "up", "added", "older", "farther", "further", "boost", "surcharge", "fee"}
DOWN_CUES = {"less", "off", "discount", "discounted", "decrease", "decreased", "decreases", "fewer", "cheaper",
             "lower", "reduce", "reduced", "reduction", "sale", "lost", "lose", "loses", "shorter", "smaller",
             "drop", "dropped", "drops", "fell", "falls", "down", "younger", "lighter", "slower", "deduct",
             "deducted", "minus", "coupon", "markdown", "depreciate", "depreciated", "spent", "spends", "spend",
             "gave", "give", "gives", "used", "uses", "use", "ate", "eats", "sold", "sells", "took", "takes", "pays",
             "paid", "donated", "donates", "broke", "broken", "died", "missed", "removed", "taxes"}
REST_CUES = {"rest", "remaining", "remainder", "left", "remain", "remains", "other", "others", "not", "still",
             "unsold", "uneaten", "unused", "undamaged", "except", "rest"}
POS_VERBS = {"buy", "buys", "bought", "get", "gets", "got", "receive", "receives", "received", "find", "finds",
             "found", "earn", "earns", "earned", "add", "adds", "added", "gain", "gains", "gained", "collect",
             "collects", "collected", "grow", "grows", "grew", "increase", "increases", "increased", "deposit",
             "deposits", "deposited", "win", "wins", "won", "plus", "more", "another", "additional", "extra",
             "makes", "made", "make", "picked", "picks", "pick", "catches", "caught", "saved", "saves", "save",
             "borrowed", "joined", "arrived", "came", "returned", "bakes", "baked", "planted", "harvested",
             "gave him", "gave her", "given", "receives", "took in", "raised", "raises", "inherited", "adopted",
             "brought", "brings", "bring", "sells for", "rise", "rises", "rose", "also", "and"}
NEG_VERBS = {"give", "gives", "gave", "sell", "sells", "sold", "eat", "eats", "ate", "eaten", "use", "uses",
             "used", "spend", "spends", "spent", "lose", "loses", "lost", "pay", "pays", "paid", "donate",
             "donates", "donated", "break", "breaks", "broke", "broken", "remove", "removes", "removed", "minus",
             "away", "discount", "off", "less", "fewer", "drank", "drinks", "drink", "left", "leaves", "died",
             "dies", "missed", "misses", "fell", "fall", "falls", "skipped", "skips", "cost", "costs", "owes",
             "owe", "lent", "loaned", "shared", "share", "shares", "giving", "selling", "eating", "spending",
             "using", "losing", "paying", "throws", "threw", "thrown", "returned", "return", "returns", "took",
             "takes", "take", "subtract", "deducted", "deduct", "withdraw", "withdrew", "withdrawn", "decrease",
             "decreased", "drop", "dropped", "except", "not", "without", "lower", "cheaper", "shorter", "younger"}


def polarity(prob, q):
    low = prob["low"]
    a, b = q["pos"][0], q["pos"][-1]
    lo, hi = clause_span(prob, a, b)
    win = [low[k] for k in range(max(lo, a - 6), a)]
    neg = any(w in NEG_VERBS for w in win)
    pos = any(w in POS_VERBS for w in win)
    if neg and not pos:
        return "-"
    if pos and not neg:
        return "+"
    return "0"


def qtype(prob):
    t = " ".join(prob["low"][prob["qstart"]:])
    out = []
    for name, pat in (("total", r"\b(total|altogether|combined|in all|together|sum|both|overall|all)\b"),
                      ("more", r"\bhow (many|much) (more|less|fewer|longer|shorter|older|younger|farther|faster|bigger|higher)\b|\bdifference\b"),
                      ("left", r"\b(left|remain|remaining|remains|rest|still|after|change|back)\b"),
                      ("each", r"\b(each|per|every|average|a day|a week|an hour|a month|a year|apiece)\b"),
                      ("howlong", r"\bhow (long|many (hours|minutes|days|weeks|months|years))\b"),
                      ("if", r"^if\b|\bif\b")):
        if re.search(pat, t):
            out.append(name)
    return out or ["plain"]


COMPARE_WORDS = ("more", "less", "fewer", "older", "younger", "longer", "shorter", "taller", "heavier",
                 "lighter", "cheaper", "higher", "lower", "bigger", "smaller", "larger", "greater", "faster",
                 "slower", "farther", "further", "expensive")


def make_leaves(prob):
    Q = prob["quants"]
    leaves = []
    n = len(Q)
    for i, q in enumerate(Q):
        bit = 1 << i
        if q["pct"]:
            val, dims, mod, desc = q["val"] / 100, (), True, "pct"
        elif q["scalar"]:
            val, dims, mod = q["val"], (), True
            desc = "mult" if q["kind"] == "mult" else "frac"
        elif q["kind"] == "clock":
            val, dims, mod, desc = q["val"], (("clock", 1),), False, "clock"
        else:
            val = q["val"]
            dims = dims_of(q["cls"], q["den_cls"])
            mod = False
            desc = ("rate" if q["den"] else "base") + ("$" if q["cls"] == "$" else ("u" if q["cls"] else "n"))
        if val == 0:
            continue
        feats = ctx_feats(prob, q, "x")
        leaves.append(Leaf(val, dims, bit, bit, mod, desc, feats, ("Q", i), i, q["pos"][0], q["sent"]))
        leaves[-1].noun = q.get("of_noun") or q.get("noun")
        leaves[-1].pol = polarity(prob, q)
        if not mod and q["kind"] != "clock":
            leaves[-1].cnt = (1 if q.get("cls") is None else 0) - (1 if q.get("den") and q.get("den_cls") is None else 0)
    base_leaves = list(leaves)
    low = prob["low"]
    # derived values: modifier m applied to referent r (r stays usable). Scalars first, then
    # comparison numbers, so "5 less than half as many" can chain.
    order = [m for m in base_leaves if m.mod] + [m for m in base_leaves if not m.mod]
    for m in order:
        q = Q[m.src]
        a, b = q["pos"][0], q["pos"][-1]
        right = low[b + 1:b + 8]
        rf = ctx_feats(prob, q, "d")
        opts = []
        if m.mod:
            opts.append(("x", lambda r, f=m.val: r * f))
            if "cues" in OPTS:
                lo, hi = clause_span(prob, a, b)
                near = set(low[max(lo, a - 8):min(hi, b + 8) + 1]) | set(low[prob["qstart"]:])
                up = bool(near & UP_CUES)
                down = bool(near & DOWN_CUES)
                rest = bool(near & REST_CUES)
            else:
                up = down = rest = True
            if q["pct"]:
                if up:
                    opts.append(("x1+", lambda r, f=m.val: r * (1 + f)))
                if down or rest:
                    opts.append(("x1-", lambda r, f=m.val: r * (1 - f)))
            elif q["kind"] == "frac" and (rest or down):
                opts.append(("x1-", lambda r, f=m.val: r * (1 - f)))
            if q["kind"] in ("frac", "mult") and not q["pct"]:
                opts.append(("/", lambda r, f=m.val: r / f))
        elif (right[:1] and right[0] in COMPARE_WORDS) or (
                any(w in right[:4] for w in COMPARE_WORDS) and ("than" in right or "as" in right)):
            opts.append(("+", lambda r, f=m.val: r + f))
            opts.append(("-", lambda r, f=m.val: r - f))
        else:
            continue
        for r in list(leaves):
            if r is m or r.mod or (r.consumed & m.consumed) or (r.covered & m.covered):
                continue
            if r.desc == "der" and r.covered & ~((1 << n) - 1):
                continue
            if not m.mod and r.dims != m.dims:
                continue
            for tag, fn in opts:
                v = fn(r.val)
                if v <= 0 or ("nice" in OPTS and (Fraction(v) * 100).denominator != 1):
                    continue
                dist = "before" if r.pos < a else "after"
                sd = "same" if r.sent == q["sent"] else ("prev" if r.sent == q["sent"] - 1 else "far")
                feats = ["dv:%s" % tag, "dv:%s|%s" % (tag, dist), "dv:%s|%s" % (tag, sd),
                         "dv:%s|r=%s" % (tag, r.desc), "dv:%s|%s|%s" % (tag, dist, sd)] + \
                        ["dv:%s|%s" % (tag, w) for w in rf]
                if r.desc == "der":
                    feats.append("dv:%s|chain" % tag)
                leaves.append(Leaf(v, r.dims, m.consumed, m.covered | r.covered, False, "der", feats,
                                   ("D", tag, m.tree, r.tree), m.src, a, q["sent"]))
                leaves[-1].cnt = r.cnt
    # unit conversions for units present in the text or the question
    have = set()
    for q in Q:
        for c in (q.get("cls"), q.get("den_cls")):
            if c:
                have.add(c)
    tgt = prob.get("target") or {}
    for (u, _) in (tgt.get("dims") or ()):
        have.add(u)
    k = n
    for val, a, b in CONVERSIONS:
        if a in have and b in have:
            dims = tuple(sorted(((a, 1), (b, -1))))
            leaves.append(Leaf(Fraction(val), dims, 1 << k, 0, False, "conv", ["conv:%s/%s" % (a, b)],
                               ("C", val, a, b), None, 10 ** 6, -1))
            k += 1
    if tgt.get("pct"):
        leaves.append(Leaf(Fraction(100), (), 1 << k, 0, False, "c100", ["c100pct"], ("C", 100, "", ""), None, 10 ** 6, -1))
        k += 1
    text = " ".join(low)
    if "kconsts" in OPTS:
        kc = []
        for pat, val, unit, tag in KNOWLEDGE:
            if re.search(pat, text):
                kc.append((val, unit, tag))
        seen = set()
        for val, unit, tag in kc:
            if (val, unit) in seen or len(seen) >= 3:
                continue
            seen.add((val, unit))
            dims = unit
            leaves.append(Leaf(Fraction(val), dims, 1 << k, 0, False, "kc", ["kc:%s" % tag],
                               ("C", val, tag, ""), None, 10 ** 6, -1))
            k += 1
    if "c12" in OPTS and re.search(r"\b(total|together|in all|combined|altogether|sum)\b", " ".join(low[:prob["qstart"]])) \
            and re.search(r"\b(more|fewer|less|times|twice|as many|as much)\b", text):
        for val in (1, 2):
            leaves.append(Leaf(Fraction(val), (), 1 << k, 0, False, "c%d" % val, ["cback%d" % val],
                               ("C", val, "", ""), None, 10 ** 6, -1))
            k += 1
    if re.search(r"\b(round trip|round-trip|to and from|there and back|back and forth|both ways|each way|and back)\b", text):
        leaves.append(Leaf(Fraction(2), (), 1 << k, 0, False, "c2", ["c2trip"], ("C", 2, "", ""), None, 10 ** 6, -1))
        k += 1
    for l in leaves:
        l.val = float(l.val)  # the search works in floats (exact answers are integers)
    return leaves, n


KNOWLEDGE = [
    (r"\bquarters?\b", Fraction(1, 4), (("$", 1),), "quarter$"),
    (r"\bdimes?\b", Fraction(1, 10), (("$", 1),), "dime"),
    (r"\bnickels?\b", Fraction(1, 20), (("$", 1),), "nickel"),
    (r"\bpenn(y|ies)\b", Fraction(1, 100), (("$", 1),), "penny"),
    (r"\b(per|a|by the|each|the) dozen\b|\bdozens\b", 12, (), "dozen"),
    (r"\bpairs?\b", 2, (), "pair"),
    (r"\bboth\b|\btwins?\b|\bcouple\b", 2, (), "both"),
    (r"\btriplets\b|\btriangles?\b|\btricycles?\b", 3, (), "three"),
    (r"\bwheels?\b|\blegs?\b|\bsquares?\b|\bquarterly\b", 4, (), "four"),
    (r"\bweekdays?\b", 5, (), "weekdays"),
    (r"\bweekends?\b", 2, (), "weekend"),
    (r"\bhexagons?\b", 6, (), "six"),
    (r"\boctopus|\bspiders?\b", 8, (), "eight"),
    (r"\bherself\b|\bhimself\b|\bincluding (her|him)\b|\bitself\b", 1, (), "self"),
]

# ---------------------------------------------------------------------------
# search

class Node:
    __slots__ = ("val", "dims", "consumed", "covered", "mod", "score", "tree", "feats", "head", "cnt")

    def __init__(self, val, dims, consumed, covered, mod, score, tree, feats, head, cnt=0):
        self.val, self.dims, self.consumed, self.covered, self.mod = val, dims, consumed, covered, mod
        self.score, self.tree, self.feats, self.head = score, tree, feats, head
        self.cnt = cnt


OPS = ("+", "-", "*", "/")
STRICT_CLASS = {}
for _u in ("inch", "foot", "yard", "mile", "meter", "cm", "km", "mm"):
    STRICT_CLASS[_u] = "len"


def _kind(x):
    if isinstance(x.tree, Leaf):
        return x.tree.desc
    return "op" + x.tree[0]


def _orient(op, a, b):
    ka, kb = _kind(a), _kind(b)
    sa, sb = dsig(a.dims), dsig(b.dims)
    if op in ("+", "*") and (ka, sa) > (kb, sb):
        return b, a, kb, ka, sb, sa
    return a, b, ka, kb, sa, sb


def pair_feats(op, ha, hb, prob):
    """Features from the two head quantities (cached per pair during search)."""
    comm = op in ("+", "*")
    ta, tb = ("S", "S") if comm else ("A", "B")
    f = []
    if ha is not None:
        f += ["%s%s|%s" % (op, ta, w) for w in ha.feats]
    if hb is not None:
        f += ["%s%s|%s" % (op, tb, w) for w in hb.feats]
    if ha is not None and hb is not None:
        if ha.sent == hb.sent and ha.sent >= 0:
            lo, hi = sorted((ha.pos, hb.pos))
            if hi - lo < 14:
                for w in set(prob["low"][lo + 1:hi]):
                    if w in CUE_WORDS:
                        f.append("%s|btw:%s" % (op, w))
            f.append("%s|same" % op)
        if not comm:
            f.append("%s|ord:%s" % (op, "ab" if ha.pos < hb.pos else "ba"))
        if op in ("+", "-"):
            pa, pb = getattr(ha, "pol", "0"), getattr(hb, "pol", "0")
            if op == "+" and pa > pb:
                pa, pb = pb, pa
            f.append("%s|pol:%s%s" % (op, pa, pb))
            f.append("%s|pol:%s%s|%s" % (op, pa, pb, "ab" if ha.pos < hb.pos else "ba"))
        na, nb = getattr(ha, "noun", None), getattr(hb, "noun", None)
        if na and nb:
            f.append("%s|noun:%s" % (op, "same" if na == nb else "diff"))
    return f


def small_feats(op, ka, kb, sa, sb, a, b, v):
    f = ["n:%s" % op, "n:%s|%s,%s" % (op, ka, kb), "n:%s|u:%s,%s" % (op, sa, sb),
         "n:%s|%s%s,%s%s" % (op, ka, sa, kb, sb)]
    if op in ("-", "/"):
        f.append("%s|big:%s" % (op, "a" if a.val > b.val else "b"))
    f.append("%s|int:%d" % (op, _isint(v)))
    return f


def node_cnt(op, a, b):
    if op in ("+", "-"):
        return a.cnt
    return max(-2, min(2, a.cnt + b.cnt if op == "*" else a.cnt - b.cnt))


def cnt_key(op, a, b):
    return (max(-2, min(2, a.cnt)), max(-2, min(2, b.cnt)))


def cnt_feats(op, a, b):
    """Counted things behave like a soft unit: 7 stickers x $13 each is money, 7 x $130 is not."""
    ca, cb = cnt_key(op, a, b)
    if op in ("+", "-"):
        return ["cnt:%s|%s" % (op, "same" if ca == cb else "diff"), "cnt:%s|%d,%d" % (op, ca, cb)]
    return ["cnt:%s|%d,%d" % (op, ca, cb), "cnt:%s|->%d" % (op, node_cnt(op, a, b))]


def node_feats(op, a, b, v, prob):
    a, b, ka, kb, sa, sb = _orient(op, a, b)
    f = small_feats(op, ka, kb, sa, sb, a, b, v) + pair_feats(op, a.head, b.head, prob)
    if "cnt" in OPTS:
        f += cnt_feats(op, a, b)
    return f


def bad_dims(d):
    for k, val in d:
        if abs(val) > 1 and not (STRICT_CLASS.get(k) == "len" and abs(val) == 2):
            return True
    return False


CLOCK = (("clock", 1),)


def _isint(v):
    return abs(v - round(v)) < 1e-9


def _iscent(v):
    return abs(v * 100 - round(v * 100)) < 1e-6


def combine(a, b, op):
    if a.dims == CLOCK or b.dims == CLOCK:
        if op == "-" and a.dims == b.dims and a.val > b.val:
            return a.val - b.val, (("hour", 1),), False
        return None
    if op in ("+", "-"):
        if a.dims != b.dims or a.mod != b.mod:
            return None
        v = round(a.val + b.val if op == "+" else a.val - b.val, 9)
        if v <= 0:
            return None
        return v, a.dims, a.mod
    if op == "*":
        if a.mod and b.mod:
            return round(a.val * b.val, 9), (), True
        d = dmul(a.dims, b.dims)
        if bad_dims(d):
            return None
        return round(a.val * b.val, 9), d, False
    if op == "/":
        if b.val == 0 or (a.mod and not b.mod):
            return None
        d = dmul(a.dims, b.dims, -1)
        if bad_dims(d):
            return None
        return round(a.val / b.val, 9), d, a.mod and b.mod
    return None


def _head(x, y):
    """The head of a combined node: its latest text quantity."""
    hx, hy = x.head, y.head
    if hx is None:
        return hy
    if hy is None:
        return hx
    return hx if hx.pos > hy.pos else hy


def search(prob, w, K=6, max_n=8, budget=4.0, gold=None, upd=None):
    """gold: set of values from the worked solution (training only); upd(good, bad) is called
    when the best node of a mask is not a gold value but a lower one is."""
    import time
    t_end = time.process_time() + budget
    leaves, n = make_leaves(prob)
    if "trainK" in OPTS and gold is not None:
        K = {1: 40, 2: 40, 3: 24, 4: 16}.get(n, 10)
    if "bigK" in OPTS and gold is None:
        K = {1: 40, 2: 40, 3: 24, 4: 16}.get(n, 10)
    if "hugeK" in OPTS and gold is None:
        K = {1: 80, 2: 80, 3: 60, 4: 40, 5: 24}.get(n, 16)
    ALL = (1 << n) - 1
    for i, q in enumerate(prob["quants"]):
        if q["val"] == 0:
            ALL &= ~(1 << i)
    if n > max_n or n == 0:
        return [], leaves
    nice = "nice" in OPTS
    usecnt = "cnt" in OPTS
    W = w.get
    pcache = {}
    scache = {}
    by_mask = defaultdict(list)
    for l in leaves:
        l.score = sum(W(f, 0.0) for f in l.feats)
        by_mask[l.consumed].append(Node(l.val, l.dims, l.consumed, l.covered, l.mod, l.score, l, l.feats, cnt=l.cnt, head=
                                        l if l.src is not None else None))
    nbits = max(l.consumed.bit_length() for l in leaves)
    masks_by_pop = defaultdict(list)
    for m in by_mask:
        masks_by_pop[bin(m).count("1")].append(m)
        by_mask[m] = _prune(by_mask[m], K * 2, gold, upd)
    for pop in range(2, nbits + 1):
        if time.process_time() > t_end:
            return None, leaves
        new = defaultdict(list)
        for p1 in range(1, pop // 2 + 1):
            p2 = pop - p1
            for m1 in masks_by_pop.get(p1, ()):
                l1 = by_mask[m1]
                for m2 in masks_by_pop.get(p2, ()):
                    if m1 & m2 or (p1 == p2 and m1 > m2):
                        continue
                    l2 = by_mask[m2]
                    for x in l1:
                        for y in l2:
                            if x.covered & y.covered & ~(x.consumed | y.consumed) & ALL and False:
                                continue
                            for op in OPS:
                                for a, b in ((x, y), (y, x)) if op in ("-", "/") else ((x, y),):
                                    r = combine(a, b, op)
                                    if r is None:
                                        continue
                                    v, d, mod = r
                                    if nice and not _iscent(v):
                                        continue
                                    oa, ob, ka, kb, sa, sb = _orient(op, a, b)
                                    key = (op, id(oa.head), id(ob.head))
                                    ps = pcache.get(key)
                                    if ps is None:
                                        ps = sum(W(f, 0.0) for f in pair_feats(op, oa.head, ob.head, prob))
                                        pcache[key] = ps
                                    nc = node_cnt(op, a, b)
                                    k2 = (op, ka, kb, sa, sb, oa.val > ob.val, _isint(v),
                                          cnt_key(op, oa, ob) if usecnt else None)
                                    ss = scache.get(k2)
                                    if ss is None:
                                        ss = sum(W(f, 0.0) for f in small_feats(op, ka, kb, sa, sb, oa, ob, v))
                                        if usecnt:
                                            ss += sum(W(f, 0.0) for f in cnt_feats(op, oa, ob))
                                        scache[k2] = ss
                                        scache[k2] = ss
                                    s = a.score + b.score + ps + ss
                                    new[m1 | m2].append(Node(v, d, m1 | m2, a.covered | b.covered, mod, s,
                                                             (op, a, b), None, _head(a, b), nc))
        for m, lst in new.items():
            if m not in by_mask:
                masks_by_pop[pop].append(m)
            by_mask[m] = _prune(lst + by_mask.get(m, []), K, gold, upd)
    finals = []
    tdims = (prob.get("target") or {}).get("dims")
    droppable = 0
    if "dropany" in OPTS:
        droppable = ALL
    elif "drop1" in OPTS:
        for i, q in enumerate(prob["quants"]):
            if q["val"] == 1 or q["kind"] in ("word",) and q["val"] <= 2:
                droppable |= 1 << i
    for m, lst in by_mask.items():
        for nd in lst:
            miss = ALL & ~nd.covered
            if nd.mod or (miss and not (miss & (miss - 1) == 0 and miss & droppable)):
                continue
            if nd.val < 0 or not _isint(nd.val):
                continue
            nd.val = float(round(nd.val))
            if tdims is not None and nd.dims != tdims:
                continue
            finals.append(nd)
    return finals, leaves


def _prune(lst, K, gold=None, upd=None):
    best = {}
    for nd in lst:
        key = (nd.val, nd.dims, nd.covered, nd.mod)
        if key not in best or nd.score > best[key].score:
            best[key] = nd
    out = sorted(best.values(), key=lambda x: -x.score)
    if gold is not None and upd is not None and out:
        gf = gold if isinstance(gold, frozenset) else frozenset(round(float(g), 6) for g in gold)
        if round(out[0].val, 6) not in gf:
            good = [x for x in out if round(x.val, 6) in gf]
            if good:
                upd(good[0], out[0])
    return out[:K]


def all_feats(nd, prob):
    out = []
    stack = [nd]
    while stack:
        x = stack.pop()
        t = x.tree
        if isinstance(t, Leaf):
            out += t.feats
        else:
            out += node_feats(t[0], t[1], t[2], x.val, prob)
            stack.append(t[1])
            stack.append(t[2])
    return out


def shape(nd):
    """The plan with numbers replaced by their kinds: a reusable solution template."""
    t = nd.tree
    if isinstance(t, Leaf):
        return t.desc if t.desc not in ("conv", "kc") else "k"
    op, a, b = t
    sa, sb = shape(a), shape(b)
    if op in ("+", "*") and sa > sb:
        sa, sb = sb, sa
    return "(%s%s%s)" % (sa, op, sb)


def leaf_roles(nd, sign=1, num=1, out=None):
    """(leaf, additive sign, numerator or denominator) for every leaf of a plan."""
    if out is None:
        out = []
    t = nd.tree
    if isinstance(t, Leaf):
        out.append((t, sign, num))
        return out
    op, a, b = t
    if op == "+":
        leaf_roles(a, sign, num, out); leaf_roles(b, sign, num, out)
    elif op == "-":
        leaf_roles(a, sign, num, out); leaf_roles(b, -sign, num, out)
    elif op == "*":
        leaf_roles(a, sign, num, out); leaf_roles(b, sign, num, out)
    else:
        leaf_roles(a, sign, num, out); leaf_roles(b, sign, -num, out)
    return out


def role_feats(nd):
    f = []
    for leaf, sg, nm in leaf_roles(nd):
        if leaf.src is None:
            continue
        role = ("+" if sg > 0 else "-") + ("n" if nm > 0 else "d")
        f.append("role:%s|%s" % (role, leaf.desc))
        for w in leaf.feats:
            if w.startswith(("xC:", "xpol", "xR:", "xL:", "xinq", "xtn", "xqn", "xper", "dv:", "xk:")):
                f.append("role:%s|%s" % (role, w))
    return f


def root_feats(nd, prob):
    t = nd.tree
    op = t[0] if isinstance(t, tuple) and t[0] in OPS else "leaf"
    qw = set(prob["low"][prob["qstart"]:])
    f = ["root:%s" % op, "root:%s|u:%s" % (op, dsig(nd.dims))]
    if "cnt" in OPTS:
        tc = (prob.get("target") or {}).get("cnt", 0)
        f.append("rcnt:%d" % max(-2, min(2, nd.cnt - tc)))
        f.append("rcnt:%d|t%d" % (max(-2, min(2, nd.cnt)), tc))
    if "roles" in OPTS:
        f += role_feats(nd)
    if "state" in OPTS:
        import state
        f += state.plan_feats(nd, prob, leaf_roles)
    if "formal" in OPTS:
        import formal
        ok = formal.verify(prob, nd.val)
        if ok is not None:
            f.append("fv:%s" % ("agree" if ok else "disagree"))
    if "shapes" in OPTS:
        sh = shape(nd)
        if len(sh) < 60:
            f.append("shape:" + sh)
            for qt in prob.get("qtype") or qtype(prob):
                f.append("shape:%s|qt:%s" % (sh, qt))
    for qt in prob.get("qtype") or qtype(prob):
        f.append("root:%s|qt:%s" % (op, qt))
        if op == "leaf" or isinstance(t, Leaf):
            f.append("root:leaf|qt:%s|%s" % (qt, t.desc if isinstance(t, Leaf) else ""))
    for w in qw:
        if w in CUE_WORDS or re.match(r"[a-z]{3,}$", w):
            f.append("root:%s|q:%s" % (op, stem(w)))
    nconst = nleaf = nder = 0
    stack = [nd]
    while stack:
        x = stack.pop()
        tt = x.tree
        if isinstance(tt, Leaf):
            nleaf += 1
            nconst += tt.desc == "conv"
            nder += tt.desc == "der"
        else:
            stack += [tt[1], tt[2]]
    f.append("nconst:%d" % nconst)
    allq = 0
    for i, q in enumerate(prob["quants"]):
        if q["val"] != 0:
            allq |= 1 << i
    miss = allq & ~nd.covered
    if miss:
        i = miss.bit_length() - 1
        q = prob["quants"][i]
        f += ["drop", "drop:%s:%s" % (q["kind"], min(q["val"], 3000)), "drop:n:%s" % q.get("noun")]
        f += ["drop|" + w for w in ctx_feats(prob, q, "")[:12]]
    f.append("nder:%d" % min(nder, 3))
    f.append("nleaf:%d" % min(nleaf, 8))
    if nd.head is not None:
        f += ["root:%s|h:%s" % (op, w) for w in nd.head.feats]
    mag = int(math.log10(float(nd.val))) if nd.val > 0 else -1
    f.append("mag:%d" % max(-1, min(mag, 6)))
    return f


def show(nd):
    t = nd.tree
    if isinstance(t, Leaf):
        return _show_leaf(t.tree)
    op, a, b = t
    return "(%s %s %s)" % (show(a), op, show(b))


def _show_leaf(t):
    if t[0] == "Q":
        return "Q%d" % t[1]
    if t[0] == "C":
        return "C%s" % t[1]
    if t[0] == "D":
        return "%s[%s]%s" % (_show_leaf(t[2]), t[1], _show_leaf(t[3]))
    return str(t)


def prepare(question):
    prob = type_quantities(extract(question))
    prob["target"] = question_target(prob)
    prob["qtype"] = qtype(prob)
    return prob


def candidates(prob, w, K=6, gold=None, upd=None, budget=4.0):
    if gold is not None:
        gold = frozenset(round(float(g), 6) for g in gold)
    finals, leaves = search(prob, w, K=K, gold=gold, upd=upd, budget=budget)
    if finals is None:
        return None
    out = []
    for nd in finals:
        rf = root_feats(nd, prob)
        s = nd.score + sum(w.get(f, 0.0) for f in rf)
        out.append((s, nd, rf))
    out.sort(key=lambda x: -x[0])
    return out


def decide(cands):
    """(answer, margin, best candidate) where margin = score gap to the best different value."""
    if not cands:
        return None, None, None
    best = {}
    for s, nd, rf in cands:
        if nd.val not in best:
            best[nd.val] = s
    vals = sorted(best.values(), reverse=True)
    margin = vals[0] - vals[1] if len(vals) > 1 else float("inf")
    return Fraction(int(round(cands[0][1].val))), margin, cands[0]


def decide_verified(cands, prob, topn=30):
    """Like decide, but skip plans that the word checks in verify.py reject."""
    from verify import check
    if not cands:
        return None, None, None
    kept = []
    for cd in cands[:topn]:
        fails, _ = check(show(cd[1]), prob)
        if not fails:
            kept.append(cd)
    if not kept:
        return decide(cands)
    return decide(kept)


def solve(question, w, threshold=0.0, K=6):
    prob = prepare(question)
    cands = candidates(prob, w, K=K)
    ans, margin, top = decide(cands)
    if ans is None or margin < threshold:
        return None, margin, (show(top[1]) if top else None), prob
    return ans, margin, show(top[1]), prob
