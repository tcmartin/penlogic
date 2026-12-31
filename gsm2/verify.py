"""Check a plan against the words of the problem.

The search may find a plan whose numbers fit but whose story is wrong. This check reads
the plan (as printed by solver.show) and refuses it when:
  * a number added or subtracted has a verb of the other direction before it
    ("gave", "sold", "ate" must be subtracted from the running stock; "bought",
    "found", "received" must be added);
  * the question asks for a total but the plan ends in a subtraction or division, or asks
    "how many more / left" but the plan does not end in a subtraction;
  * a comparison number is applied against its word ("3 more than" applied as minus,
    when the referent comes first).
It returns a list of the checks that failed (empty = consistent) and how many checks
applied, so the confidence model can use both.
"""
import re

from solver import polarity, NEG_VERBS, POS_VERBS

ATOM = re.compile(r"[QC][0-9./]+(?:\[[^\]]+\][QC][0-9./]+)*")


def parse(expr):
    toks = []
    i = 0
    while i < len(expr):
        c = expr[i]
        if c in "()":
            toks.append(c)
            i += 1
        elif c == " ":
            i += 1
        elif c in "+-*/" and i + 1 < len(expr) and expr[i + 1] == " ":
            toks.append(c)
            i += 1
        else:
            m = ATOM.match(expr, i)
            if not m:
                raise ValueError(expr[i:])
            toks.append(m.group(0))
            i = m.end()
    pos = [0]

    def node():
        t = toks[pos[0]]
        if t == "(":
            pos[0] += 1
            a = node()
            op = toks[pos[0]]
            pos[0] += 1
            b = node()
            assert toks[pos[0]] == ")"
            pos[0] += 1
            return (op, a, b)
        pos[0] += 1
        return t
    return node()


def additive_terms(t, sign=1, out=None):
    """Flatten +/- chains into (sign, subtree)."""
    if out is None:
        out = []
    if isinstance(t, tuple) and t[0] in "+-":
        additive_terms(t[1], sign, out)
        additive_terms(t[2], sign if t[0] == "+" else -sign, out)
    else:
        out.append((sign, t))
    return out


def leaf_q(atom):
    m = re.match(r"Q(\d+)$", atom) if isinstance(atom, str) else None
    return int(m.group(1)) if m else None


def check(expr, prob):
    fails, applied = [], 0
    try:
        t = parse(expr)
    except (ValueError, IndexError, AssertionError):
        return ["unparsed"], 0
    Q = prob["quants"]
    qt = set(prob.get("qtype") or [])
    root = t[0] if isinstance(t, tuple) else "leaf"
    # question type vs root
    if "more" in qt:
        applied += 1
        if root != "-":
            fails.append("more-not-minus")
    elif "total" in qt and "left" not in qt:
        applied += 1
        if root in ("-", "/"):
            fails.append("total-root-%s" % root)
    if "left" in qt and "total" not in qt and "more" not in qt:
        applied += 1
        if root not in ("-", "*", "/"):
            fails.append("left-root-%s" % root)
    # signs of plain quantities in additive chains, relative to the first term
    def walk(x):
        if isinstance(x, tuple):
            if x[0] in "+-":
                terms = additive_terms(x)
                s0 = terms[0][0]
                for sgn, sub in terms:
                    i = leaf_q(sub)
                    if i is None:
                        continue
                    pol = polarity(prob, Q[i])
                    if pol == "0" or sub is terms[0][1]:
                        continue
                    rel = sgn * s0
                    nonlocal_applied[0] += 1
                    if (pol == "+" and rel < 0) or (pol == "-" and rel > 0):
                        fails.append("sign-Q%d" % i)
                for _, sub in terms:
                    if isinstance(sub, tuple):
                        walk(sub)
            else:
                walk(x[1])
                walk(x[2])
    nonlocal_applied = [0]
    walk(t)
    applied += nonlocal_applied[0]
    # comparison derivations against their word, when the referent comes first
    low = prob["low"]
    for atom in re.findall(ATOM, expr):
        for m in re.finditer(r"Q(\d+)\[([+-])\]Q(\d+)", atom):
            i, tag, r = int(m.group(1)), m.group(2), int(m.group(3))
            if i >= len(Q) or r >= len(Q):
                continue
            b = Q[i]["pos"][-1]
            w = low[b + 1] if b + 1 < len(low) else ""
            if Q[r]["pos"][0] < Q[i]["pos"][0] and w in ("more", "fewer", "less", "older", "younger", "longer", "shorter", "taller"):
                applied += 1
                want = "+" if w in ("more", "older", "longer", "taller") else "-"
                if tag != want:
                    fails.append("cmp-Q%d" % i)
    return fails, applied
