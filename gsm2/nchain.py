"""Groups named by nouns, with comparisons between them.

  "Janet counts 30 crows and 60% more hawks than crows. How many birds in total?" -> 30 + 48
  "There are 12 red apples and 3 times as many green apples as red apples. How many green?"

Each number either sets a group ("30 crows") or defines one from another ("60% more hawks
than crows", "twice as many pens as pencils", "5 fewer cats than dogs"). Groups are
matched by their head noun or by the word before it ("red apples" / "green apples").
The question asks for one group, the difference of two, or the total. Every number must
be used; anything else refuses.
"""
import re
from fractions import Fraction

from quant import stem

STOP = {"the", "a", "an", "of", "as", "than", "and", "many", "much", "more", "fewer", "less", "times", "there",
        "are", "is", "were", "was", "has", "have", "had", "in", "on", "at", "to", "for", "with", "his", "her",
        "their", "its", "she", "he", "they", "it", "that", "this", "number", "amount", "total", "how", "do",
        "does", "did", "what", "if", "all", "there", "also", "which", "who", "be", "been"}
TRANSFER = {"gave", "give", "gives", "sold", "sell", "sells", "ate", "eats", "lost", "loses", "spent", "spends",
            "used", "uses", "left", "remaining", "rest", "each", "per", "every", "price", "cost", "costs",
            "paid", "pays", "buy", "bought", "buys", "share", "shared", "split", "if", "then", "after", "before",
            "week", "day", "month", "year", "hour", "minute", "old", "age", "ago"}


def _np(words):
    """Key words of a noun phrase: up to two content words."""
    out = [stem(w) for w in words if re.match(r"[a-z]+$", w) and w not in STOP]
    return tuple(out[:2])


def _match(key, ents):
    """Find the entity whose key ends with the same head and shares the modifier, if any."""
    cands = [e for e in ents if e[-1:] == key[-1:] and (len(key) == 1 or len(e) == 1 or e == key)]
    if len(cands) == 1:
        return cands[0]
    exact = [e for e in ents if e == key]
    return exact[0] if len(exact) == 1 else None


def solve_nchain(prob):
    Q = prob["quants"]
    low = prob["low"]
    if not 2 <= len(Q) <= 4 or any(q["inq"] or q["kind"] in ("clock", "money", "freq", "dozen") for q in Q):
        return None
    body = low[:prob["qstart"]]
    if set(body) & TRANSFER or any(q.get("cls") for q in Q):
        return None
    defs = []  # (key, kind, args, refkey)
    for q in Q:
        b = q["pos"][-1]
        right = low[b + 1:b + 12]
        stop = next((i for i, w in enumerate(right) if w in (",", ".", ";", "and", "but", "?")), len(right))
        seg = right[:stop]
        if q["pct"] or q["kind"] in ("mult", "frac"):
            f = q["val"] / 100 if q["pct"] else q["val"]
            if seg[:1] in (["more"], ["fewer"], ["less"]) and "than" in seg and q["pct"]:
                k = seg.index("than")
                key, ref = _np(seg[1:k]), _np(seg[k + 1:])
                mul = 1 + f if seg[0] == "more" else 1 - f
            elif seg[:2] in (["as", "many"], ["as", "much"]) and "as" in seg[2:]:
                k = 2 + seg[2:].index("as")
                key, ref = _np(seg[2:k]), _np(seg[k + 1:])
                mul = f
            else:
                return None
            if not key or not ref:
                return None
            defs.append((key, "mul", mul, ref))
        else:
            if seg[:1] in (["more"], ["fewer"], ["less"]) and "than" in seg:
                k = seg.index("than")
                key, ref = _np(seg[1:k]), _np(seg[k + 1:])
                if not key or not ref:
                    return None
                defs.append((key, "add", q["val"] if seg[0] == "more" else -q["val"], ref))
            elif not any(w in seg for w in ("as", "than", "times", "more", "fewer", "less", "of")):
                if q.get("elided") or seg[:1] in (["in"], ["on"], ["at"], ["for"]):
                    return None
                key = _np(seg[:3])
                if not key:
                    return None
                defs.append((key, "set", q["val"], None))
            else:
                return None
    if not any(kind != "set" for _, kind, _, _ in defs):
        return None
    if re.search(r"\b(combined|together|legs|sides|wheels|same way|back|dozen|each|per)\b", " ".join(body)):
        return None
    ents = {}
    pending = list(defs)
    for _ in range(4):
        rest = []
        for key, kind, arg, ref in pending:
            if kind == "set":
                if key in ents:
                    return None
                ents[key] = Fraction(arg)
                continue
            r = _match(ref, list(ents))
            if r is None:
                rest.append((key, kind, arg, ref))
                continue
            if key in ents:
                return None
            ents[key] = ents[r] * arg if kind == "mul" else ents[r] + arg
        pending = rest
        if not pending:
            break
    if pending or len(ents) < 2 or any(v < 0 for v in ents.values()):
        return None
    qt = low[prob["qstart"]:]
    qs = " ".join(qt)
    m = re.search(r"\bhow many (more|fewer|less) ([a-z ]+?) (?:than|does|did|do|are|were|is|was) ", qs)
    if m:
        k = qs.index(" than ") if " than " in qs else -1
        if k < 0:
            return None
        a = _match(_np(m.group(2).split()), list(ents))
        b = _match(_np(qs[k + 6:].split()), list(ents))
        if a is None or b is None or a == b:
            return None
        ans = ents[a] - ents[b] if m.group(1) == "more" else ents[b] - ents[a]
    elif re.search(r"\b(total|altogether|in all|combined|together|all together)\b", qs):
        qn = {stem(w) for w in qt if re.match(r"[a-z]+$", w)}
        heads = [e for e in ents if e[-1] in qn]
        ans = sum(ents[e] for e in heads) if heads else sum(ents.values())
        if re.search(r"\b(legs|sides|wheels|feet|pieces|slices)\b", qs):
            return None
    else:
        m = re.search(r"\bhow many ([a-z ]+?) (?:does|did|do|are|were|is|was|will|can|has|have)\b", qs)
        if not m:
            return None
        a = _match(_np(m.group(1).split()), list(ents))
        if a is None:
            return None
        ans = ents[a]
    if ans.denominator != 1 or ans < 0:
        return None
    return ans
