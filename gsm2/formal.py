"""Formal check of an answer against the facts of the story (z3).

The world-state annotator (state.py) gives every number an owner, a thing and an event.
Here each fact becomes a constraint over stock variables, one version per owner per
event:
  "Ann has 12"              A0 = 12
  "she buys 5 more"         A1 = A0 + 5
  "she gives 4 to Ben"      A2 = A1 - 4, B1 = B0 + 4
  "Ben has 3 more than Ann" B = A + 3;  "twice as many as Ann"  B = 2 A;  "20% more"  B = 1.2 A
  "together they have 40"   A + B = 40
plus non-negative stocks, whole numbers for counted things. The question becomes a target
term (one owner's stock, now or at the start; a total; a difference).

An answer is *verified* when the constraints with target = answer are satisfiable and the
constraints with target != answer are not, so the story forces that answer. If any number
cannot be turned into a constraint, there is no model and nothing is verified: the check
never guesses. Its own precision is measured on dev (test_formal.py).
"""
import re
from fractions import Fraction

import z3

from state import annotate

TOTAL = re.compile(r"\b(total|together|combined|in all|altogether|sum|both)\b")
ORIG = re.compile(r"\b(originally|at first|initially|at the start|to begin with|in the beginning|start(ed)? with|before)\b")
MORE_W = {"more", "older", "longer", "taller", "heavier", "bigger", "larger", "greater"}
LESS_W = {"less", "fewer", "younger", "shorter", "lighter", "smaller", "cheaper"}


class NoModel(Exception):
    pass


def build(prob):
    """Return (solver, target term) or raise NoModel."""
    st = annotate(prob)
    Q = prob["quants"]
    low = prob["low"]
    if not 1 <= len(Q) <= 8:
        raise NoModel("size")
    things = {a["thing"] for a in st["ann"] if a["thing"] and a["thing"] not in ("them", "it", "more", "time")}
    money = any(q.get("cls") == "$" for q in Q)
    if any(q.get("cls") not in (None, "$") and not q["scalar"] for q in Q):
        raise NoModel("measured units")
    integer = not money
    body = " ".join(low[:prob["qstart"]])
    if re.search(r"\b(each|per|every|batch(es)?|trips?|profit|worth|legs|heads|needs?|cost|costs|price|remain|wants?|if|would|could|can|hour|minute|day|week|month|year|times a)\b", body):
        raise NoModel("words the model does not cover")
    qthing = (prob.get("target") or {}).get("noun")
    if things and qthing and qthing not in things and not any(t[:4] in " ".join(low[prob["qstart"]:]) for t in things):
        raise NoModel("question asks about another thing")
    s = z3.Solver()
    s.set("timeout", 2000)
    ver = {}      # owner -> list of z3 variables (versions)
    count = [0]

    def new(owner):
        count[0] += 1
        v = z3.Int("%s_%d" % (owner, count[0])) if integer else z3.Real("%s_%d" % (owner, count[0]))
        s.add(v >= 0)
        ver.setdefault(owner, []).append(v)
        return v

    def cur(owner):
        if owner not in ver:
            return new(owner)
        return ver[owner][-1]

    def num(x):
        x = Fraction(x)
        return z3.RealVal(str(x.numerator) + "/" + str(x.denominator)) if x.denominator != 1 else z3.IntVal(int(x))

    skip = set()
    ents_all = [k for i, k in __import__("state").entities(prob)]
    for qi, (q, an) in enumerate(zip(Q, st["ann"])):
        if qi in skip:
            continue
        ev = an["event"][2:] if an["event"].startswith("q:") else an["event"]
        own = an["owner"]
        a, b = q["pos"][0], q["pos"][-1]
        right = low[b + 1:b + 12]
        clause = low[max(0, a - 10):b + 10]
        if own is None:
            raise NoModel("no owner")
        v = num(q["val"] / 100 if q["pct"] else q["val"])
        if ev == "set":
            sent = [low[i] for i in range(len(low)) if prob["sent"][i] == q["sent"]]
            ents_here = {o for (o, i) in [(aa["owner"], 0) for aa in st["ann"]] if o}
            near = " ".join(low[max(0, a - 6):b + 7])
            if TOTAL.search(near) and (re.search(r"\b(and|they|both)\b", " ".join(low[max(0, a - 10):a])) or
                                                 re.search(r"\bthey\b|^there (are|were|is|was)\b", " ".join(sent))):
                names = [o for o in dict.fromkeys(ents_all) if o]
                mention = [o for o in dict.fromkeys(ents_all) if o in sent or o + "'s" in sent]
                group = mention if len(mention) >= 2 else names
                if len(group) < 2:
                    raise NoModel("total of one")
                s.add(z3.Sum([cur(o) for o in group]) == v)
            elif own in ver:
                s.add(cur(own) == v)
            else:
                s.add(new(own) == v)
        elif ev in ("gain", "loss"):
            old = cur(own)
            s.add(new(own) == (old + v if ev == "gain" else old - v))
        elif ev in ("give", "get"):
            other = an["other"]
            if other is None:
                raise NoModel("transfer without partner")
            o1, t1 = cur(own), cur(other)
            d = v if ev == "get" else -v
            s.add(new(own) == o1 + d)
            s.add(new(other) == t1 - d)
        elif ev == "cmp" and qi + 1 < len(Q) and Q[qi + 1]["kind"] == "mult" and Q[qi + 1]["pos"][0] <= b + 4:
            # "8 more than twice as many pencils as Sabrina": one fact, own = 2 ref + 8
            k = Q[qi + 1]
            r2 = low[k["pos"][-1] + 1:k["pos"][-1] + 10]
            m = re.search(r"\bas (?:many |much )?(?:[a-z]+ )?(?:as )?([a-z]+)", " ".join(r2))
            ref = m.group(1) if m and m.group(1) in set(ents_all) else None
            if ref is None or ref == own:
                raise NoModel("comparison without referent")
            w = next((x for x in right[:3] if x in MORE_W | LESS_W), None)
            s.add(cur(own) == cur(ref) * num(k["val"]) + (v if w in MORE_W else -v))
            skip.add(qi + 1)
        elif ev == "cmp":
            ref = an["other"]
            if ref is None or ref == own:
                raise NoModel("comparison without referent")
            w = next((x for x in right[:3] if x in MORE_W | LESS_W), None)
            if w is None:
                raise NoModel("comparison word")
            s.add(cur(own) == cur(ref) + (v if w in MORE_W else -v))
        elif ev == "mod":
            # "twice as many as Ann", "half as many as Ann", "20% more than Ann"
            names = [x["owner"] for x in st["ann"]] + [st["qent"]]
            m = re.search(r"\b(?:as|than) (?:many |much )?(?:[a-z]+ )?(?:as |than )?([a-z]+)", " ".join(right))
            ref = None
            if m:
                cand = m.group(1)
                known = set(ver) | {x for x in names if x}
                ref = cand if cand in known else None
            if ref is None or ref == own:
                raise NoModel("modifier without referent")
            if q["pct"]:
                w = right[0] if right else ""
                if w in MORE_W:
                    s.add(cur(own) == cur(ref) * (1 + v))
                elif w in LESS_W:
                    s.add(cur(own) == cur(ref) * (1 - v))
                else:
                    raise NoModel("percent form")
            else:
                if not ("as" in right[:3] or "times" in right[:2]):
                    raise NoModel("modifier form")
                s.add(cur(own) == cur(ref) * v)
        else:
            raise NoModel("event " + ev)
    qt = " ".join(low[prob["qstart"]:])
    if re.search(r"\b(each|per|every|average|percent|times|hours?|minutes?|days?|weeks?)\b", qt):
        raise NoModel("question form")
    if len(things) > 1:
        raise NoModel("several things")
    qents = [e for e in st["qents"] if e in ver]
    m = re.search(r"\bhow (many|much) (more|fewer|less)\b", qt)
    if m:
        if len(qents) != 2:
            raise NoModel("difference needs two owners")
        t = cur(qents[0]) - cur(qents[1])
        if m.group(2) != "more":
            t = -t
    elif TOTAL.search(qt) or re.search(r"\bthey\b", qt):
        group = qents if len(qents) >= 2 else list(ver)
        t = z3.Sum([cur(o) for o in group])
    else:
        qe = st["qent"]
        if qe not in ver:
            raise NoModel("question owner unknown")
        t = ver[qe][0] if ORIG.search(qt) else cur(qe)
    return s, t


def forced_value(prob):
    """The value the story forces for the question, or None."""
    try:
        s, t = build(prob)
    except NoModel:
        return None
    if s.check() != z3.sat:
        return None
    val = s.model().eval(t, model_completion=True)
    s.push()
    s.add(t != val)
    r = s.check()
    s.pop()
    if r != z3.unsat:
        return None
    try:
        f = Fraction(str(val.as_fraction())) if z3.is_rational_value(val) else Fraction(val.as_long())
    except Exception:
        return None
    return f


def verify(prob, answer):
    """True if the story forces exactly this answer, False if it forces another, None if unknown."""
    fv = prob.get("_forced", "unset")
    if fv == "unset":
        fv = forced_value(prob)
        prob["_forced"] = fv
    if fv is None:
        return None
    return abs(float(fv) - float(answer)) < 1e-9
