"""Quantity relations read from the dependency tree.

relations_in(T, ants) -> list of dicts, one per relation stated in the sentence:
  {"type": "more",     "subject", "than", "thing", "value"}   subject is always the larger side
  {"type": "times",    "subject", "than", "thing", "value"}   "twice as many", "half as many" (0.5)
  {"type": "rate",     "thing", "value", "unit", "per"}        "$2 each", "$15 an hour", "60 miles per hour",
                                                                "each box holds 12 pencils"
  {"type": "percent",  "kind": part|discount|increase, "subject", "of", "value"}
  {"type": "fraction", "thing", "owner", "value"}               "half of his money", "a quarter of the apples"
  {"type": "rest",     "thing"}                                 "the rest of the apples", "the remaining pages"
Every relation also carries "i" (anchor token) and "sent". Names are as written in "subject"/"than"
(callers lowercase); common nouns are lemmas.

Also: quantity(T, i) describes the number in a noun phrase: value, unit, per, proportion, each.
"""
import re
from fractions import Fraction

FRAC_WORDS = {"half": Fraction(1, 2), "halves": Fraction(1, 2), "third": Fraction(1, 3), "thirds": Fraction(1, 3),
              "quarter": Fraction(1, 4), "quarters": Fraction(1, 4), "fourth": Fraction(1, 4), "fourths": Fraction(1, 4),
              "fifth": Fraction(1, 5), "fifths": Fraction(1, 5), "sixth": Fraction(1, 6), "eighth": Fraction(1, 8),
              "tenth": Fraction(1, 10), "tenths": Fraction(1, 10), "sevenths": Fraction(1, 7), "seventh": Fraction(1, 7),
              "ninth": Fraction(1, 9), "twelfth": Fraction(1, 12), "hundredth": Fraction(1, 100)}
FACTOR_WORDS = {"twice": 2, "double": 2, "doubled": 2, "triple": 3, "tripled": 3, "thrice": 3, "quadruple": 4,
                "half": Fraction(1, 2)}
MORE_W = {"more", "older", "taller", "longer", "heavier", "bigger", "larger", "higher", "greater", "extra", "further",
          "farther", "faster", "richer", "wider", "deeper", "later"}
LESS_W = {"fewer", "less", "younger", "shorter", "lighter", "smaller", "lower", "cheaper", "slower", "earlier",
          "narrower", "shallower", "poorer"}
TIME_UNITS = {"second", "minute", "hour", "day", "week", "month", "year", "decade", "century", "night", "weekend",
              "morning", "evening", "afternoon", "semester", "season", "shift", "lap"}
MEASURE_UNITS = {"centimetre", "millimetre", "millilitre", "litre", "kilogram", "gram", "ounce", "tonne",
                 "mile", "kilometer", "kilometre", "km", "meter", "metre", "foot", "feet", "inch", "yard", "centimeter",
                 "pound", "ounce", "gram", "kilogram", "kg", "lb", "ton", "tonne", "liter", "litre", "gallon", "quart",
                 "pint", "cup", "degree", "acre", "calorie", "milliliter", "ml", "mph", "page", "word", "point"}
MONEY = {"$", "dollar", "cent", "penny", "euro", "buck", "£", "€", "pound sterling"}
DISCOUNT_W = {"discount", "off", "sale", "reduction", "markdown", "cheaper", "decrease", "drop", "cut", "less"}
INCREASE_W = {"increase", "raise", "rise", "more", "markup", "increased", "raised", "grew", "growth", "higher", "tip", "tax",
              "increases", "rises", "rose", "hike", "extra"}
REST_W = {"rest", "remainder", "remaining", "others", "leftover", "leftovers", "other"}
NUMWORD = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
           "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
           "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
           "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100, "thousand": 1000, "a": 1, "an": 1,
           "dozen": 12, "million": 1000000}


def number(w):
    """Numeric value of a token (digits, words, '20%', '1/4', '$5'), or None."""
    t = w.form.lower().replace(",", "").lstrip("$£€").rstrip("%")
    if re.fullmatch(r"\d+/\d+", t):
        a, b = t.split("/")
        return Fraction(int(a), int(b)) if int(b) else None
    try:
        return Fraction(t)
    except (ValueError, ZeroDivisionError):
        pass
    if t in NUMWORD and t not in ("a", "an"):
        return Fraction(NUMWORD[t])
    m = re.fullmatch(r"(\w+)-(\w+)", t)
    if m and m.group(1) in NUMWORD and m.group(2) in NUMWORD:
        return Fraction(NUMWORD[m.group(1)] + NUMWORD[m.group(2)])
    return None


def is_percent(T, w):
    return w.form.endswith("%") or any(c.form in ("%",) or c.lemma.lower() == "percent" for c in T.children(w.i)) or \
        (w.head and T[w.head].lemma.lower() in ("percent", "%") ) or w.lemma.lower() in ("percent", "%")


def num_tokens(T, i):
    """(value, token) pairs for the number attached to noun i ('3 apples', '$5', 'two dozen')."""
    out = []
    w = T[i]
    v = number(w)
    if v is not None and w.upos in ("NUM", "SYM", "X", "NOUN", "PROPN") and re.search(r"\d|^[a-z]+$", w.form.lower()) and (w.upos == "NUM" or re.search(r"\d", w.form)):
        out.append((v, w))
    for c in T.children(i):
        if c.deprel in ("nummod", "nummod:gov") or (c.upos == "NUM" and c.deprel in ("compound", "det", "amod")):
            v = number(c)
            if v is not None:
                for g in T.children(c.i):
                    gv = number(g)
                    if gv is not None and g.deprel in ("compound", "nummod") and g.i < c.i and v in (12, 100, 1000, 1000000):
                        v = v * gv
                out.append((v, c))
        elif c.form.lower() == "dozen":
            m = [number(g) for g in T.children(c.i) if number(g) is not None]
            if any(T[j].form.lower() == "half" for j in range(max(1, c.i - 2), c.i)):
                m = [Fraction(1, 2)]
            out.append((Fraction(12) * (m[0] if m else 1), c))
    return out


UNIT_NORM = {"km": "kilometre", "kilometer": "kilometre", "kms": "kilometre", "m": "metre", "meter": "metre",
             "cm": "centimetre", "centimeter": "centimetre", "mm": "millimetre", "millimeter": "millimetre",
             "kg": "kilogram", "kgs": "kilogram", "kilo": "kilogram", "g": "gram", "l": "litre", "liter": "litre",
             "ml": "millilitre", "milliliter": "millilitre", "mi": "mile", "lb": "pound", "lbs": "pound", "oz": "ounce",
             "hr": "hour", "hrs": "hour", "h": "hour", "min": "minute", "mins": "minute", "sec": "second",
             "secs": "second", "ft": "foot", "feet": "foot", "in.": "inch", "yd": "yard"}


def unit_of(T, i):
    u = _unit_of(T, i)
    return UNIT_NORM.get(u, u)


def _unit_of(T, i):
    w = T[i]
    l = w.lemma.lower()
    if l in MONEY or w.form in MONEY or any(c.form in ("$", "£", "€") for c in T.children(i)):
        return "dollar" if (l in ("$", "dollar", "buck") or w.form == "$" or any(c.form == "$" for c in T.children(i))) else l
    return l


def unit_kind(unit):
    if unit in ("dollar", "cent", "penny", "euro", "$", "money", "cash", "buck", "salary", "wage", "allowance", "savings", "budget"):
        return "money"
    if unit in TIME_UNITS:
        return "duration"
    if unit in MEASURE_UNITS:
        return "measure"
    return "count"


def _resolve(T, i, ants):
    """Name or lemma for the referent of token i (pronouns through coreference, appositions to names)."""
    if i is None:
        return None
    w = T[i]
    if w.upos == "PRON" and ants is not None and (w.sent, w.i) in ants:
        return ants[(w.sent, w.i)].get("head")
    if w.upos == "PROPN":
        flat = [c.form for c in T.children(i) if c.deprel == "flat"]
        return " ".join([w.form] + flat) if flat else w.form
    ap = [c for c in T.children(i) if c.deprel == "appos" and c.upos == "PROPN"]
    if ap:
        return ap[0].form
    if w.upos == "PRON":
        return w.form.lower()
    return w.lemma.lower()


def _owner(T, i, ants):
    """The possessor of noun i ("his money" -> him -> name), or None."""
    for c in T.children(i):
        if c.deprel.startswith("nmod:poss"):
            return _resolve(T, c.i, ants)
    return None


def _pred(T, i):
    """Clause predicate governing token i."""
    k = i
    for _ in range(8):
        w = T[k]
        if w.upos in ("VERB",) or w.deprel == "root" or any(c.deprel in ("cop", "nsubj", "nsubj:pass") for c in T.children(k)):
            if w.upos in ("VERB", "AUX", "ADJ") or any(c.deprel in ("cop", "nsubj", "nsubj:pass") for c in T.children(k)):
                return k
        if not w.head:
            return k
        k = w.head
    return k


def _clause(T, p):
    out, st = set(), [p]
    while st:
        k = st.pop()
        out.add(k)
        for c in T.children(k):
            if c.deprel in ("conj", "advcl", "ccomp", "acl:relcl", "parataxis") and c.upos in ("VERB", "AUX"):
                continue
            st.append(c.i)
    return out


def _subject(T, i, ants, poss=False):
    p = _pred(T, i)
    for c in T.children(p):
        if c.deprel in ("nsubj", "nsubj:pass", "nsubj:outer"):
            from .roles import is_animate
            if poss and c.upos == "NOUN" and not is_animate(T, c.i):    # "Ada's age", not "his brother"
                o = _owner(T, c.i, ants)
                if o:
                    return o, c.i
            return _resolve(T, c.i, ants), c.i
    # subject shared with a coordinated or controlling verb
    h = T[p].head
    if h and T[p].deprel in ("conj", "xcomp"):
        for c in T.children(h):
            if c.deprel in ("nsubj", "nsubj:pass"):
                return _resolve(T, c.i, ants), c.i
    return None, None


def _after(T, k, ants, words=("than", "as")):
    """Referent of the phrase introduced by token k ('than Ben', 'as Ada did', 'than Ben's')."""
    w = T[k]
    # 'than' as case marker: its head is the compared phrase
    if w.deprel == "case" and w.head:
        h = T[w.head]
        if h.upos in ("NOUN", "PROPN", "PRON", "NUM"):
            own = _owner(T, h.i, ants)
            return own or _resolve(T, h.i, ants)
        for c in T.children(h.i):
            if c.deprel in ("nsubj", "nsubj:pass"):
                return _resolve(T, c.i, ants)
    if w.deprel == "mark" and w.head:
        for c in T.children(w.head):
            if c.deprel in ("nsubj", "nsubj:pass"):
                return _resolve(T, c.i, ants)
        h = T[w.head]
        if h.upos in ("NOUN", "PROPN", "PRON"):
            return _resolve(T, h.i, ants)
    for j in range(k + 1, min(len(T.w) + 1, k + 4)):
        x = T[j]
        if x.upos in ("PROPN", "PRON", "NOUN"):
            own = _owner(T, j, ants) if x.upos == "NOUN" else None
            return own or _resolve(T, j, ants)
    return None


def _factor_before(T, k):
    """Factor word(s) just before token k: twice / three times / half / a third / 1.5 times."""
    low = lambda j: T[j].form.lower() if 1 <= j <= len(T.w) else ""
    j = k - 1
    if low(j) in FACTOR_WORDS:
        return Fraction(FACTOR_WORDS[low(j)]), [j]
    if low(j) in ("times",):
        v = number(T[j - 1]) if j - 1 >= 1 else None
        if v is not None:
            return v, [j - 1]
    if low(j) in FRAC_WORDS:
        v = number(T[j - 1]) if j - 1 >= 1 else None
        base = FRAC_WORDS[low(j)]
        return (base * v if v is not None else base), [j]
    return None, []


def relations_in(T, ants=None, context=None):
    """context: dict carried across sentences ({"last_counted": lemma}) for 'the rest'."""
    out = []
    context = context if context is not None else {}
    W = T.w
    n = len(W)
    low = [None] + [w.form.lower() for w in W]
    sent = W[0].sent if W else 0
    seen_anchor = set()
    for w in W:
        l = w.form.lower()
        # ---------------------------------------------------------------- more / fewer ... than
        if (l in MORE_W or l in LESS_W or (w.xpos in ("JJR", "RBR") and l not in ("rather",))) and l not in ("other",):
            than = None
            for j in range(w.i + 1, min(n + 1, w.i + 8)):
                if low[j] == "than":
                    than = j
                    break
                if low[j] in (".", ";", "and", "but") and j > w.i + 1:
                    break
            if than is None:
                continue
            # number: on the comparative, on the noun it modifies, or a measure noun ("3 years older")
            thing, val, toks = None, None, []
            target = T[w.head] if w.head and w.deprel in ("amod", "advmod", "det", "nummod") and T[w.head].upos in ("NOUN", "PROPN") else None
            if target is not None:
                thing = target.lemma.lower()
                nt = num_tokens(T, target.i)
                if nt:
                    val, toks = nt[0][0], [nt[0][1].i]
            for c in T.children(w.i):
                if val is None and c.deprel in ("nummod", "obl:npmod", "obl:unmarked", "nmod:npmod", "nmod:unmarked", "obl", "advmod"):
                    nt = num_tokens(T, c.i)
                    if nt:
                        val, toks = nt[0][0], [nt[0][1].i]
                        if c.upos == "NOUN" or c.upos == "SYM":
                            thing = unit_of(T, c.i)
            if val is None:
                # "$5 more", "5 more" with the number just before
                j = w.i - 1
                if j >= 1:
                    v = number(T[j])
                    if v is not None:
                        val, toks = v, [j]
                        if j - 1 >= 1 and T[j - 1].form in ("$",):
                            thing = "dollar"
                    elif T[j].upos == "NOUN" and num_tokens(T, j):
                        val = num_tokens(T, j)[0][0]; thing = unit_of(T, j); toks = [j]
            if val is None:
                continue
            if thing is None:
                thing = {"older": "year", "younger": "year", "taller": "inch", "shorter": "inch"}.get(l)
            subj, si = _subject(T, w.i, ants, poss=True)
            ref = _after(T, than, ants)
            if not subj or not ref:
                continue
            a, b = (subj, ref) if (l in MORE_W or (w.xpos in ("JJR", "RBR") and l not in LESS_W)) else (ref, subj)
            out.append({"type": "more", "subject": a, "than": b, "thing": thing, "value": val, "i": w.i, "sent": sent})
            seen_anchor.add(w.i)
        # "Compared with Dev, Priya has six extra books"
        if l in ("compared", "relative") and w.i + 1 <= n and low[w.i + 1] in ("with", "to"):
            ref = None
            for j in range(w.i + 2, min(n + 1, w.i + 5)):
                if T[j].upos in ("PROPN", "NOUN", "PRON"):
                    ref = _owner(T, j, ants) or _resolve(T, j, ants); break
            for j in range(w.i + 2, n + 1):
                if low[j] in ("extra", "more", "fewer", "less", "additional"):
                    nt = None; thing = None
                    host = T[j].head and T[T[j].head]
                    if host and host.upos == "NOUN":
                        thing = host.lemma.lower(); nt = num_tokens(T, host.i)
                    if nt and ref:
                        subj, _ = _subject(T, j, ants, poss=True)
                        if subj:
                            a, b = (subj, ref) if low[j] in ("extra", "more", "additional") else (ref, subj)
                            out.append({"type": "more", "subject": a, "than": b, "thing": thing, "value": nt[0][0], "i": w.i, "sent": sent})
                    break
        # "Ada's stickers outnumber Ben's by 4", "Ada's score exceeds Ben's by 4"
        if w.upos == "VERB" and w.lemma.lower() in ("outnumber", "exceed", "outweigh", "surpass", "top", "outscore", "outsell", "outlast", "outrun"):
            by = [c for c in T.children(w.i) if c.deprel.startswith("obl") and any(g.form.lower() == "by" for g in T.children(c.i))]
            sj = [c for c in T.children(w.i) if c.deprel == "nsubj"]
            ob = [c for c in T.children(w.i) if c.deprel == "obj"]
            if by and sj and ob:
                nt = num_tokens(T, by[0].i)
                if nt:
                    subj = _owner(T, sj[0].i, ants) or _resolve(T, sj[0].i, ants)
                    ref = _owner(T, ob[0].i, ants) or _resolve(T, ob[0].i, ants)
                    thing = sj[0].lemma.lower() if _owner(T, sj[0].i, ants) else (unit_of(T, by[0].i) if by[0].upos == "NOUN" else None)
                    out.append({"type": "more", "subject": subj, "than": ref, "thing": thing, "value": nt[0][0], "i": w.i, "sent": sent})
        # ---------------------------------------------------------------- N times as many ... as
        if l == "as" and w.i + 1 <= n and low[w.i + 1] in ("many", "much", "long", "far", "old", "big", "tall", "large", "heavy", "often", "fast"):
            fac, ft = _factor_before(T, w.i)
            if fac is None:
                continue
            close = None
            for j in range(w.i + 2, min(n + 1, w.i + 9)):
                if low[j] == "as":
                    close = j
                    break
            if close is None:
                continue
            thing = None
            m = T[w.i + 1]
            if m.head and T[m.head].upos == "NOUN" and T[m.head].i > m.i:
                thing = T[m.head].lemma.lower()
            elif w.i + 2 <= n and T[w.i + 2].upos == "NOUN":
                thing = T[w.i + 2].lemma.lower()
            subj, si = _subject(T, w.i, ants, poss=True)
            ref = _after(T, close, ants)
            if thing is None:
                # "as many as Ben": the thing last counted, in this sentence or before
                for j in range(w.i - 1, 0, -1):
                    x = T[j]
                    if x.upos == "NOUN" and (num_tokens(T, j) or x.xpos == "NNS"):
                        thing = x.lemma.lower(); break
                thing = thing or context.get("last_counted")
            if subj and ref:
                out.append({"type": "times", "subject": subj, "than": ref, "thing": thing, "value": fac, "i": w.i, "sent": sent})
        # "twice the number of cards that Ada has", "half the amount of money"
        if w.upos == "NOUN" and w.i > 1 and (low[w.i - 1] == "the" or l in ("number", "amount", "quantity", "size", "count")):
            fac, ft = _factor_before(T, w.i - 1 if low[w.i - 1] == "the" else w.i)
            if fac is not None and not (w.i > 2 and low[w.i - 2] in ("as",)):
                of = [c for c in T.children(w.i) if c.deprel.startswith("nmod") and any(g.form.lower() == "of" for g in T.children(c.i))]
                if l in ("number", "amount", "quantity", "size", "count"):
                    thing = of[0].lemma.lower() if of else None
                else:
                    thing = l
                    of = [w]
                ref = None
                for host in ([of[0]] if of else []) + [w]:
                    for c in T.children(host.i):
                        if c.deprel.startswith("acl"):
                            for g in T.children(c.i):
                                if g.deprel in ("nsubj", "nsubj:pass"):
                                    ref = ref or _resolve(T, g.i, ants)
                        elif c.deprel.startswith("nmod:poss") and host is w and l not in ("number", "amount"):
                            ref = ref or _resolve(T, c.i, ants)
                subj, si = _subject(T, w.i, ants)
                if subj and ref:
                    out.append({"type": "times", "subject": subj, "than": ref, "thing": thing, "value": fac, "i": w.i, "sent": sent})
        # ---------------------------------------------------------------- percent
        per_cent = l == "cent" and w.i > 2 and low[w.i - 1] == "per" and number(T[w.i - 2]) is not None
        if (w.form.endswith("%") and number(w) is not None) or (l in ("percent", "per cent", "%") and w.i > 1 and number(T[w.i - 1]) is not None) or per_cent:
            val = number(w) if w.form.endswith("%") else (number(T[w.i - 2]) if per_cent else number(T[w.i - 1]))
            anchor = w if w.form.endswith("%") else T[w.i]
            span = set(range(max(1, w.i - 4), min(n + 1, w.i + 5)))
            words = {low[j] for j in span} | {T[j].lemma.lower() for j in span}
            kind = "discount" if words & DISCOUNT_W else ("increase" if words & INCREASE_W else "part")
            hv = T[_pred(T, w.i)]
            if "down" in words and hv.lemma.lower() in ("mark", "knock", "bring", "slash", "cut", "drop", "go", "take"):
                kind = "discount"
            elif "up" in words and hv.lemma.lower() in ("mark", "put", "push", "go", "drive", "jack", "bump"):
                kind = "increase"
            if hv.lemma.lower() in ("go", "climb", "jump", "grow", "rise", "increase", "raise", "soar") and (
                    "up" in words or hv.lemma.lower() != "go"):
                kind = "increase"
            elif hv.lemma.lower() in ("fall", "drop", "decrease", "cut", "reduce", "lower", "slash", "decline", "shrink") or (
                    hv.lemma.lower() == "go" and "down" in words):
                kind = "discount"
            of = None
            host = anchor
            if anchor.head and T[anchor.head].lemma.lower() in ("percent", "%"):
                host = T[anchor.head]
            for c in T.children(host.i):
                if c.deprel.startswith("nmod") and any(g.form.lower() == "of" for g in T.children(c.i)):
                    of = _resolve(T, c.i, ants)
            if kind == "part":
                subj = None
                if of is None:
                    # fronted "Of the students, 20% are girls"
                    for k2 in sorted(_clause(T, _pred(T, host.i))):
                        x = T[k2]
                        if x.upos in ("NOUN", "PROPN") and any(g.form.lower() == "of" for g in T.children(x.i) if g.deprel == "case") and x.i < host.i:
                            of = _resolve(T, x.i, ants); break
                if host.deprel in ("nsubj", "nsubj:pass"):
                    p = _pred(T, host.i)
                    pw = T[p]
                    if any(c.deprel == "cop" for c in T.children(p)) and pw.upos in ("NOUN", "PROPN"):
                        subj = pw.lemma.lower()
                    else:
                        o = [c for c in T.children(p) if c.deprel in ("obj",)]
                        subj = o[0].lemma.lower() if o else None
                else:
                    subj, _ = _subject(T, host.i, ants)
                    if subj is not None:
                        subj = subj.lower() if T[_subject(T, host.i, ants)[1]].upos != "PROPN" else subj
                if of is None:
                    # "X make up 20% of the class" handled above; "X is 20% of Y"
                    for c in T.children(host.i):
                        if c.deprel.startswith("nmod"):
                            of = _resolve(T, c.i, ants)
                out.append({"type": "percent", "kind": "part", "subject": subj, "of": of, "value": val, "i": w.i, "sent": sent})
            else:
                target = None
                # "a 20% discount on the shirt", "an increase in the rent"
                dn = anchor if anchor.upos == "NOUN" else (T[anchor.head] if anchor.head else None)
                if of is None and dn is not None and dn.lemma.lower() in DISCOUNT_W | INCREASE_W:
                    for c in T.children(dn.i):
                        if c.deprel.startswith("nmod") and any(g.form.lower() in ("on", "in", "of", "for") for g in T.children(c.i)):
                            of = _resolve(T, c.i, ants)
                p_ = _pred(T, w.i)
                if of is None:
                    # "took 20% off the shirt", "a discount on the shirt" attached to the verb
                    for k2 in sorted(_clause(T, p_)):
                        x = T[k2]
                        cs = [g.form.lower() for g in T.children(x.i) if g.deprel == "case"]
                        if x.upos in ("NOUN", "PROPN") and cs and cs[0] in ("off", "on", "for") and x.lemma.lower() not in DISCOUNT_W | INCREASE_W:
                            of = _resolve(T, x.i, ants); break
                if of is None:
                    ob = [c for c in T.children(p_) if c.deprel == "obj" and c.lemma.lower() not in DISCOUNT_W | INCREASE_W and not c.form.endswith("%")
                          and c.lemma.lower() not in ("percent", "%")]
                    if ob:
                        o = ob[0]
                        if o.lemma.lower() in ("price", "cost", "rent", "fee", "salary", "wage", "fare", "bill"):
                            of_ = [c for c in T.children(o.i) if c.deprel.startswith("nmod")]
                            of = of_[0].lemma.lower() if of_ and of_[0].lemma.lower() not in ("price",) else o.lemma.lower()
                            if o.lemma.lower() in ("rent", "fee", "salary", "wage", "fare", "bill"):
                                of = o.lemma.lower()
                        else:
                            of = _resolve(T, o.i, ants)
                if of is None:
                    s_, si = _subject(T, w.i, ants)
                    if si and T[si].lemma.lower() in ("price", "cost", "rent", "fee", "salary", "wage", "fare", "bill"):
                        of_ = [c for c in T.children(si) if c.deprel.startswith("nmod")]
                        of = of_[0].lemma.lower() if of_ else T[si].lemma.lower()
                    elif si and T[si].upos in ("NOUN", "PROPN") and T[si].lemma.lower() not in DISCOUNT_W | INCREASE_W:
                        of = T[si].lemma.lower()
                if of is None:
                    for j in list(range(w.i + 1, min(n + 1, w.i + 6))) + list(range(w.i - 1, 0, -1)):
                        x = T[j]
                        if x.upos == "NOUN" and x.lemma.lower() not in DISCOUNT_W | INCREASE_W | {"percent", "price", "cost"}:
                            target = x.lemma.lower()
                            if x.i < w.i:
                                continue
                            break
                    # 'price of the shirt' / subject of the clause
                    s_, si = _subject(T, w.i, ants)
                    if target is None or (s_ and T[si].upos == "NOUN"):
                        if s_ and si and T[si].lemma.lower() in ("price", "cost", "rent", "fee", "salary", "wage"):
                            of_ = [c for c in T.children(si) if c.deprel.startswith("nmod")]
                            target = of_[0].lemma.lower() if of_ else T[si].lemma.lower()
                        elif s_ and si and T[si].upos == "NOUN":
                            target = T[si].lemma.lower()
                out.append({"type": "percent", "kind": kind, "subject": kind, "of": of or target, "value": val, "i": w.i, "sent": sent})
        # ---------------------------------------------------------------- fractions of a whole
        hy = re.fullmatch(r"([a-z]+)-([a-z]+)", l)
        if hy and hy.group(2) in FRAC_WORDS and hy.group(1) in NUMWORD:
            FRAC_WORDS.setdefault(l, FRAC_WORDS[hy.group(2)] * NUMWORD[hy.group(1)])
        if l in FRAC_WORDS and w.upos in ("NOUN", "NUM", "ADJ", "DET", "ADV") or re.fullmatch(r"\d+/\d+", l):
            if l in ("half",) and w.i + 1 <= n and low[w.i + 1] == "as":
                pass     # factor, handled above
            else:
                v = number(w) if "/" in l else FRAC_WORDS.get(l)
                prevnum = number(T[w.i - 1]) if w.i > 1 and T[w.i - 1].upos == "NUM" else None
                if prevnum is None and w.i > 2 and T[w.i - 1].form == "-" and number(T[w.i - 2]) is not None:
                    prevnum = number(T[w.i - 2])      # "two-thirds" split at the hyphen
                if prevnum is not None and l in FRAC_WORDS:
                    v = v * prevnum
                whole = None
                for c in T.children(w.i):
                    if c.deprel.startswith("nmod") and any(g.form.lower() == "of" for g in T.children(c.i)):
                        whole = c
                if whole is None and w.head and w.deprel in ("det:predet", "det", "nummod", "amod", "nmod:npmod", "compound") and T[w.head].upos == "NOUN":
                    whole = T[w.head]
                if whole is None and w.i + 1 <= n and low[w.i + 1] == "of":
                    for j in range(w.i + 2, min(n + 1, w.i + 6)):
                        if T[j].upos in ("NOUN", "PRON", "PROPN"):
                            whole = T[j]
                            break
                if whole is None and w.i + 1 <= n and low[w.i + 1] in ("the", "his", "her", "their", "my", "its", "our", "your"):
                    for j in range(w.i + 2, min(n + 1, w.i + 5)):
                        if T[j].upos == "NOUN":
                            whole = T[j]
                            break
                if whole is not None and v is not None:
                    thing = _resolve(T, whole.i, ants)
                    if whole.upos == "PRON" and ants is not None and (whole.sent, whole.i) in ants:
                        thing = (ants[(whole.sent, whole.i)].get("head") or "").lower()
                    owner = _owner(T, whole.i, ants)
                    out.append({"type": "fraction", "thing": (thing or "").lower() if whole.upos != "PROPN" else thing,
                                "owner": owner, "value": v, "i": w.i, "sent": sent})
        # ---------------------------------------------------------------- the rest
        if w.lemma.lower() == "leave" and w.deprel.startswith("acl") and w.head and T[w.head].upos == "NOUN" and (
                any(c.deprel == "aux:pass" for c in T.children(w.i)) or w.xpos == "VBN"):
            out.append({"type": "rest", "thing": T[w.head].lemma.lower(), "i": w.i, "sent": sent})
        if l in REST_W and (l != "other" or (w.i + 1 <= n and low[w.i + 1] in ("ones",))) and (
                l not in ("remaining", "leftover") or w.deprel in ("amod", "compound")) and (l not in ("others",) or w.i > 1 and low[w.i - 1] == "the"):
            thing = None
            for c in T.children(w.i):
                if c.deprel.startswith("nmod") and any(g.form.lower() == "of" for g in T.children(c.i)):
                    thing = _resolve(T, c.i, ants)
            if thing is None and w.deprel in ("amod", "compound") and w.head and T[w.head].upos == "NOUN":
                thing = T[w.head].lemma.lower()
            if thing is None:
                # the rest of what was last counted
                for j in range(w.i - 1, 0, -1):
                    x = T[j]
                    if x.upos == "NOUN" and (num_tokens(T, j) or x.xpos == "NNS") and x.lemma.lower() not in TIME_UNITS:
                        thing = x.lemma.lower()
                        break
                if thing is None:
                    thing = context.get("last_counted")
            out.append({"type": "rest", "thing": thing.lower() if thing else None, "i": w.i, "sent": sent})
        # ---------------------------------------------------------------- rates
        r = rate_at(T, w, ants) or period_rate(T, w, ants)
        if r is not None:
            out.append(r)
    for w in T.w:
        if w.upos == "NOUN" and num_tokens(T, w.i) and w.lemma.lower() not in TIME_UNITS | MONEY:
            context["last_counted"] = w.lemma.lower()
    return out


PERIOD_ADJ = {"hourly": "hour", "daily": "day", "weekly": "week", "monthly": "month", "yearly": "year", "annual": "year",
              "annually": "year", "nightly": "night"}
SPEED_UNITS = {"mph": ("mile", "hour"), "km/h": ("kilometre", "hour"), "kph": ("kilometre", "hour"),
               "km/hr": ("kilometre", "hour"), "kmh": ("kilometre", "hour"), "m/s": ("metre", "second")}


def period_rate(T, w, ants):
    """'her hourly wage is $15', 'paid $15 hourly', 'travels at 90 km/h'."""
    l = w.form.lower()
    if l in SPEED_UNITS:
        nt = [(number(T[w.i - 1]), T[w.i - 1])] if w.i > 1 and number(T[w.i - 1]) is not None else num_tokens(T, w.i)
        if nt:
            s_, _ = _subject(T, w.i, ants)
            u, p = SPEED_UNITS[l]
            return {"type": "rate", "thing": (s_ or "").lower() or None, "value": nt[0][0], "unit": u, "per": p, "i": w.i, "sent": w.sent}
    if l in PERIOD_ADJ:
        p_ = _pred(T, w.i)
        # the money in the clause
        for k in sorted(_clause(T, p_)):
            x = T[k]
            nt = num_tokens(T, k)
            if nt and unit_kind(unit_of(T, k)) == "money":
                owner = None
                host = T[w.head] if w.head else None
                if host is not None and host.upos == "NOUN":
                    owner = _owner(T, host.i, ants)
                if owner is None:
                    owner, _ = _subject(T, w.i, ants)
                    if _ and T[_].upos == "NOUN" and _owner(T, _, ants):
                        owner = _owner(T, _, ants)
                return {"type": "rate", "thing": (owner or "").lower() or None, "value": nt[0][0], "unit": "dollar",
                        "per": PERIOD_ADJ[l], "i": w.i, "sent": w.sent}
    return None


def rate_at(T, w, ants):
    """A rate anchored at token w: w is 'each'/'apiece'/'per'/'every'/'a(n)' introducing the
    denominator, or 'each' determining a subject noun ('each box holds 12 pencils')."""
    l = w.form.lower()
    n = len(T.w)
    sent = w.sent
    if l not in ("each", "apiece", "per", "every", "a", "an", "an", "piece", "one"):
        return None
    if l in ("a", "an", "one", "every", "each") and w.deprel == "det" and w.head and T[w.head].upos == "NOUN" and T[w.head].i > w.i:
        noun = T[w.head]
        nl = noun.lemma.lower()
        if nl in TIME_UNITS and noun.deprel not in ("nsubj", "nsubj:pass"):
            # "earns fifteen dollars each hour", "drives 60 miles every hour"
            p = _pred(T, noun.i)
            for c in T.children(p):
                nt = num_tokens(T, c.i)
                if nt and c.deprel in ("obj", "obl", "obl:npmod", "obl:unmarked", "nsubj"):
                    if c.i == noun.i:
                        continue
                    s_, si = _subject(T, p, ants)
                    unit = unit_of(T, c.i)
                    r = {"type": "rate", "thing": (s_ or nl).lower() if s_ else nl, "value": nt[0][0],
                         "unit": "dollar" if unit == "$" else unit, "per": nl, "i": w.i, "sent": sent}
                    pn = num_tokens(T, noun.i)
                    if pn:
                        r["per_value"] = pn[0][0]
                    return r
            for c in T.children(noun.head or 0) if noun.head else []:
                pass
        if noun.deprel in ("nsubj", "nsubj:pass") and (l in ("each", "every") or T[_pred(T, noun.i)].lemma.lower() in ("cost", "sell", "be", "weigh", "hold", "contain", "have", "take", "fetch", "go", "run", "price", "charge", "retail", "come")):
            p = _pred(T, noun.i)
            for c in T.children(p):
                if c.i == noun.i:
                    continue
                nt = num_tokens(T, c.i)
                if nt and c.deprel in ("obj", "obl", "obl:npmod", "obl:unmarked", "xcomp", "nmod", "root") or (nt and c.deprel == "obl"):
                    unit = unit_of(T, c.i)
                    if l in ("a", "an", "one") and unit_kind(unit) not in ("money", "measure", "duration"):
                        continue
                    return {"type": "rate", "thing": nl, "value": nt[0][0], "unit": "dollar" if unit == "$" else unit,
                            "per": nl, "i": w.i, "sent": sent, "each": True}
            pw = T[p]
            nt = num_tokens(T, p)
            if nt and pw.upos in ("NOUN", "SYM", "NUM"):
                unit = unit_of(T, p)
                return {"type": "rate", "thing": nl, "value": nt[0][0], "unit": "dollar" if unit == "$" else unit,
                        "per": nl, "i": w.i, "sent": sent, "each": True}
        if l in ("each", "every") and noun.deprel.startswith(("obl", "nmod")) and nl not in TIME_UNITS:
            # "There are 12 pencils in each box"
            p = _pred(T, noun.i)
            for c in T.children(p):
                nt = num_tokens(T, c.i)
                if nt and c.i != noun.i and c.deprel in ("nsubj", "obj", "nsubj:pass"):
                    unit = unit_of(T, c.i)
                    return {"type": "rate", "thing": nl, "value": nt[0][0], "unit": "dollar" if unit == "$" else unit,
                            "per": nl, "i": w.i, "sent": sent, "each": True}
        if l in ("a", "an", "one", "every") and not (nl in MEASURE_UNITS | TIME_UNITS and noun.i == w.i + 1 and w.i > 1 and (
                num_tokens(T, w.i - 1) or (w.i > 2 and num_tokens(T, w.i - 2)) or T[w.i - 1].upos == "NUM")):
            return None
    # quantity Q the rate applies to: the nearest number-bearing noun before w (or w's head)
    def q_before(k):
        for j in range(k - 1, max(0, k - 5), -1):
            x = T[j]
            nt = num_tokens(T, j)
            if nt and x.upos in ("NOUN", "SYM", "NUM", "PROPN"):
                host = x
                if x.upos == "NUM" and x.head and T[x.head].upos in ("NOUN", "SYM"):
                    host = T[x.head]
                return nt[0][0], host
        return None, None
    if l in ("per", "a", "an", "every"):
        # denominator noun right after
        if w.i + 1 > n:
            return None
        d = T[w.i + 1]
        if d.upos == "NUM" and w.i + 2 <= n and T[w.i + 2].upos == "NOUN" and l in ("per", "every"):
            d = T[w.i + 2]       # "every 30 seconds": the number is picked up below as the denominator
        if d.upos != "NOUN":
            return None
        per = d.lemma.lower()
        if l in ("a", "an") and per not in TIME_UNITS | MEASURE_UNITS | {"piece", "person", "head", "item", "box", "pack", "bag", "ticket", "visit", "week", "class", "lesson", "game", "night", "ride", "trip"}:
            return None
        if l in ("a", "an") and not (d.deprel in ("nmod:npmod", "nmod:unmarked", "obl:npmod", "obl:unmarked", "obl:tmod", "nmod:tmod", "nmod", "obl") or d.head != 0):
            return None
        per_n = None
        pn = num_tokens(T, d.i)
        if pn:
            per_n = pn[0][0]
        val, host = q_before(w.i)
        if val is None:
            return None
        if per_n is not None and host is not None and any(t.i == host.i or t.head == host.i for _, t in pn):
            return None
        unit = unit_of(T, host.i)
        if unit_kind(unit) in ("money",) and per not in TIME_UNITS and per not in MEASURE_UNITS:
            thing = per                     # "$5 per pen": price of a pen
        elif unit_kind(unit) in ("money",) and per in MEASURE_UNITS:
            # "cheese costs $8 per kilogram": the item priced is the clause's subject or object
            p_ = _pred(T, host.i)
            it = [c for c in T.children(p_) if c.deprel in ("nsubj", "nsubj:pass", "obj") and c.i != host.i and c.upos in ("NOUN", "PROPN")]
            thing = it[0].lemma.lower() if it else per
        else:
            s, _ = _subject(T, host.i, ants)
            thing = (s.lower() if s and not s[:1].isupper() else s) if s else per
            if s and _ and T[_].upos == "PROPN":
                thing = s.lower()
        r = {"type": "rate", "thing": thing, "value": val, "unit": unit if unit != "$" else "dollar", "per": per,
             "i": w.i, "sent": sent}
        if per_n is not None:
            r["per_value"] = per_n
        return r
    if l in ("each", "apiece", "piece"):
        # '$2 each' / '2 dollars apiece': each after the quantity
        if False and w.deprel in ("det",) and w.head and T[w.head].upos == "NOUN" and T[w.head].i > w.i:
            subj = T[w.head]
            p = _pred(T, subj.i)
            for c in T.children(p):
                if c.i == subj.i:
                    continue
                nt = num_tokens(T, c.i)
                if nt and c.deprel in ("obj", "obl", "obl:npmod", "obl:unmarked", "nsubj", "xcomp", "nmod"):
                    unit = unit_of(T, c.i)
                    return {"type": "rate", "thing": subj.lemma.lower(), "value": nt[0][0],
                            "unit": "dollar" if unit == "$" else unit, "per": subj.lemma.lower(), "i": w.i, "sent": sent,
                            "each": True}
            return None
        val, host = q_before(w.i)
        if val is None:
            return None
        unit = unit_of(T, host.i)
        # the item priced: the clause subject or object noun that is not the money
        p = _pred(T, host.i)
        item = None
        for c in T.children(p):
            if c.i != host.i and c.upos in ("NOUN", "PROPN", "PRON") and c.deprel in ("nsubj", "nsubj:pass", "obj"):
                it = _resolve(T, c.i, ants)
                if c.upos == "PRON" and ants is not None and (c.sent, c.i) in ants:
                    it = ants[(c.sent, c.i)].get("head")
                item = (it or "").lower()
                if c.deprel == "obj":
                    break
        if item is None:
            return None
        return {"type": "rate", "thing": item, "value": val, "unit": "dollar" if unit == "$" else unit, "per": item,
                "i": w.i, "sent": sent}
    return None
