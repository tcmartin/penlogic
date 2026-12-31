"""Pure rate problems: the answer is a product or quotient of all the numbers.

  "Weng earns $12 an hour. She babysat 50 minutes. How much did she earn?" -> 12 * 50 / 60
  "A car goes 60 miles per hour. How far does it go in 3 hours?"          -> 60 * 3

Each number is either multiplied or divided; a unit conversion (60 min/h, 7 days/week,
...) may be applied when both units occur. The units must cancel to exactly the unit the
question asks for, which must be a measured unit (money, time, length, weight, volume).
If more than one value fits, or the text has words of adding or comparing, refuse.
"""
import itertools
import re
from fractions import Fraction

from solver import make_leaves, dmul

BAD = re.compile(r"\b(more|less|fewer|than|left|remain|remaining|rest|total|altogether|combined|together|both|and then|"
                 r"spent|spend|gave|give|lost|sold|sells|bought|buys|already|another|additional|extra|plus|minus|"
                 r"difference|profit|save|saved|discount|off|tax|tip|percent|half|twice|times|double|triple|"
                 r"if|but|instead|except|first|second|third|other|each other|both)\b")


def solve_products(prob):
    Q = prob["quants"]
    tgt = prob.get("target") or {}
    td = tgt.get("dims")
    if not td or not 2 <= len(Q) <= 4:
        return None
    if any(q["scalar"] or q["pct"] or q["kind"] in ("clock", "dozen") for q in Q):
        return None
    if BAD.search(" ".join(prob["low"])):
        return None
    leaves, n = make_leaves(prob)
    base = [l for l in leaves if l.src is not None and l.desc != "der"]
    conv = [l for l in leaves if l.desc == "conv"]
    if len(base) != len(Q):
        return None
    # every measured quantity must carry a unit (counts are free and make plans ambiguous)
    if sum(1 for l in base if not l.dims) > 1:
        return None
    if len({l.dims for l in base}) != len(base):
        return None
    if re.search(r"\b(old|age|ago|born|area|square|halved|every \d|on [a-z]+day|weekdays|weekends?|whole|finish|goal|need|needs|complete|halfway)\b", " ".join(prob["low"])):
        return None
    vals = set()
    for signs in itertools.product((1, -1), repeat=len(base)):
        if signs[0] == -1 and all(s == -1 for s in signs):
            continue
        v = Fraction(1)
        d = ()
        for s, l in zip(signs, base):
            v = v * l.val if s == 1 else v / l.val
            d = dmul(d, l.dims, s)
        for cs in itertools.product((0, 1, -1), repeat=len(conv)):
            vv, dd = v, d
            for s, c in zip(cs, conv):
                if s:
                    vv = vv * c.val if s == 1 else vv / c.val
                    dd = dmul(dd, c.dims, s)
            if dd == td and vv > 0 and vv.denominator == 1:
                vals.add(vv)
    if len(vals) != 1:
        return None
    return vals.pop()
