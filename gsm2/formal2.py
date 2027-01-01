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

TOTAL = re.compile(r"\b(total|together|combined|in all|altogether|sum|both|everyone|all of them)\b")
ORIG = re.compile(r"\b(originally|at first|initially|at the start|to begin with|in the beginning|start(ed)? with|before)\b")
MORE_W = {"more", "older", "longer", "taller", "heavier", "bigger", "larger", "greater"}
LESS_W = {"less", "fewer", "younger", "shorter", "lighter", "smaller", "cheaper"}


class NoModel(Exception):
    pass


PATTERNS = set()
TARGET = [None]          # a fixed target spec (used while mining target choices)
TARGET_MODEL = [None]    # a learned chooser: f(prob, asked clause, question owners, owners) -> spec
SPECS = ("stock0", "stock1", "init0", "sumq", "sumall", "diff", "rdiff")


def target_term(spec, qents, owners, ver, cur, qt, st):
    if spec in ("stock0", "stock1", "init0"):
        k = 0 if spec != "stock1" else 1
        cand = qents if qents else ([st["qent"]] if st["qent"] in ver else [])
        if k >= len(cand):
            raise NoModel("target owner")
        return ver[cand[k]][0] if spec == "init0" else cur(cand[k])
    if spec == "sumq":
        if len(qents) < 2:
            raise NoModel("target group")
        return z3.Sum([cur(o) for o in qents])
    if spec == "sumall":
        if len(owners) < 2:
            raise NoModel("target group")
        return z3.Sum([cur(o) for o in owners])
    if spec in ("diff", "rdiff"):
        if len(qents) < 2:
            raise NoModel("target pair")
        d = cur(qents[0]) - cur(qents[1])
        return d if spec == "diff" else -d
    raise NoModel("target spec")   # strict patterns switched on (measured in test_formal2.py before being kept)


def _real_den(prob, q):
    """quant.py sometimes gives money an 'each' rate from a word in the previous sentence."""
    low = prob["low"]
    if q.get("den") not in ("item", "each"):
        return bool(q.get("den"))
    a, b = q["pos"][0], q["pos"][-1]
    return any(prob["sent"][k] == q["sent"] and low[k] in ("each", "apiece", "per")
               for k in range(max(0, a - 6), min(len(low), b + 4)))


from state import GAIN as GAIN_W_ALL, LOSS as LOSS_W_ALL


_LEX = [None]


def lexicon():
    if _LEX[0] is None:
        import json, os
        d = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "lexicon_exp.json")))
        _LEX[0] = {"gain": set(d["gain"]), "loss": set(d["loss"])}
    return _LEX[0]


def build(prob):
    """Return (solver, target term) or raise NoModel."""
    st = annotate(prob, lexicon()) if "lex" in PATTERNS else annotate(prob)
    Q = prob["quants"]
    low = prob["low"]
    if not 1 <= len(Q) <= 8:
        raise NoModel("size")
    things = {a["thing"] for a in st["ann"] if a["thing"] and a["thing"] not in ("them", "it", "more", "time")}
    # pattern "rate": "$12 an hour" times "5 hours" is one amount of money
    rate_pairs = {}      # partner index -> rate index
    eff = {i: q.get("cls") for i, q in enumerate(Q)}
    if "rate" in PATTERNS:
        real_den = lambda q: _real_den(prob, q)
        for i, q in enumerate(Q):
            if not q.get("den") or q["scalar"] or not real_den(q):
                continue
            cands = []
            for j, p in enumerate(Q):
                if j == i or p["scalar"] or (p.get("den") and real_den(p)) or j in rate_pairs:
                    continue
                thing = p.get("of_noun") or p.get("noun")
                if q.get("den_cls") and p.get("cls") == q["den_cls"]:
                    cands.append(j)
                elif not q.get("den_cls") and (thing == q["den"] or (q["den"] in ("item", "each") and j == i - 1 and p["sent"] == q["sent"])):
                    cands.append(j)
            if len(cands) != 1:
                raise NoModel("rate without a unique amount")
            rate_pairs[cands[0]] = i
            eff[cands[0]] = q.get("cls")
            eff[i] = None
        things = {t for k, t in enumerate(a["thing"] for a in st["ann"]) if t and t not in ("them", "it", "more", "time")
                  and k not in rate_pairs}
    money = any(eff[i] == "$" for i in range(len(Q)))
    units = {eff[i] for i, q in enumerate(Q) if eff[i] not in (None, "$") and not q["scalar"] and i not in rate_pairs.values()}
    unit_words = ""
    if units:
        # pattern "unit": every measured amount is in one unit, and the question asks for that unit
        tdims = (prob.get("target") or {}).get("dims")
        if "unit" not in PATTERNS or len(units) != 1 or money or any(eff[i] is None and not q["scalar"] and i not in rate_pairs.values() for i, q in enumerate(Q)) \
                or (tdims is not None and tdims != ((next(iter(units)), 1),)):
            raise NoModel("measured units")
        unit_words = next(iter(units))
    integer = not money and not units
    body = " ".join(low[:prob["qstart"]])
    guard = r"\b(each|per|every|batch(es)?|trips?|profit|worth|legs|heads|needs?|cost|costs|price|remain|wants?|if|would|could|can|hour|minute|day|week|month|year|times a)\b"
    if unit_words:
        body = re.sub(r"\b%ss?\b" % unit_words, " ", body)
    if rate_pairs:
        body = re.sub(r"\b(each|per|every|an? (hour|day|week|month|year|minute))\b", " ", body)
        for i in rate_pairs.values():
            if Q[i].get("den"):
                body = re.sub(r"\b%ss?\b" % re.escape(Q[i]["den"]), " ", body)
        for j in rate_pairs:
            if Q[j].get("cls"):
                body = re.sub(r"\b%ss?\b" % re.escape(Q[j]["cls"]), " ", body)
    pairs = dict(rate_pairs)
    if "each" in PATTERNS:
        for i, q in enumerate(Q):
            r = low[q["pos"][-1] + 1:q["pos"][-1] + 3]
            if i > 0 and (r[:1] in (["each"], ["apiece"]) or r[:2] == ["per", "one"]) and Q[i - 1]["sent"] == q["sent"] \
                    and not Q[i - 1]["scalar"] and not q["scalar"] and Q[i - 1].get("cls") is None:
                pairs[i - 1] = i
        if pairs:
            body = re.sub(r"\b(each|apiece)\b", " ", body)
    if re.search(guard, body):
        raise NoModel("words the model does not cover")
    if "guards" in PATTERNS:
        text = " ".join(low)
        # time shifts, the ambiguous "N times more", unknown starting amounts, ratios
        if re.search(r"\b(next year|last year|years? ago|ago|turned|in \d+ years|will be|from now|times (more|fewer|less|as few))\b|\bsome (money|games|cookies|marbles|\w+s)\b|\bratio\b|\d+ colon \d+", text):
            raise NoModel("guarded form")
        if re.search(r"\b(profit|percentage|percent|ratio|average|split|share|each)\b", " ".join(low[prob["qstart"]:])):
            raise NoModel("guarded question")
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

    skip = set(rate_pairs.values())
    ents_all = [k for i, k in __import__("state").entities(prob)]
    for qi, (q, an) in enumerate(zip(Q, st["ann"])):
        if qi in skip:
            continue
        ev = an["event"][2:] if an["event"].startswith("q:") else an["event"]
        if ev == "rate" and "rate" in PATTERNS and not _real_den(prob, Q[qi]):
            ev = "set"
        own = an["owner"]
        a, b = q["pos"][0], q["pos"][-1]
        right = low[b + 1:b + 12]
        clause = low[max(0, a - 10):b + 10]
        if own is None:
            if "noowner" not in PATTERNS:
                raise NoModel("no owner")
            own = "_world"
        v = num(q["val"] / 100 if q["pct"] else q["val"])
        if qi in rate_pairs:
            ra = st["ann"][rate_pairs[qi]]
            rev = ra["event"][2:] if ra["event"].startswith("q:") else ra["event"]
            if rev in ("gain", "loss", "give", "get") and ev == "set":
                ev, own = rev, ra["owner"] or own
            if eff[qi] == "$" and ev == "gain":
                a0 = q["pos"][0]
                if set(low[max(0, a0 - 8):a0]) & {"buy", "buys", "bought", "purchase", "purchases", "purchased", "orders", "ordered"}:
                    ev = "loss"      # buying things costs money
        if qi in pairs:
            v = v * num(Q[pairs[qi]]["val"])
            skip.add(pairs[qi])
        if ev == "set":
            sent = [low[i] for i in range(len(low)) if prob["sent"][i] == q["sent"]]
            ents_here = {o for (o, i) in [(aa["owner"], 0) for aa in st["ann"]] if o}
            lo_n = max(0, a - 6)
            ifs = [i for i in range(max(0, a - 12), a) if low[i] == "if" and prob["sent"][i] == q["sent"]]
            if ifs and "fixes" in PATTERNS:
                lo_n = max(lo_n, ifs[-1])   # "... combined if Quinn has $20": the fact is only the if-clause
            near = " ".join(low[lo_n:b + 7])
            if TOTAL.search(near) and (re.search(r"\b(and|they|both|their)\b", " ".join(low[max(0, a - 10):a])) or
                                                 re.search(r"\bthey\b|^there (are|were|is|was)\b", " ".join(sent))):
                names = [o for o in dict.fromkeys(ents_all) if o]
                mention = [o for o in dict.fromkeys(ents_all) if o in sent or o + "'s" in sent]
                group = mention if len(mention) >= 2 else names
                if len(group) < 2:
                    raise NoModel("total of one")
                s.add(z3.Sum([cur(o) for o in group]) == v)
            elif own in ver:
                if "twice" in PATTERNS or ("rate" in PATTERNS and len(ver[own]) > 1):
                    raise NoModel("owner stated twice")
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
        elif ev == "mod" and "pctstock" in PATTERNS and own in ver and "of" in right[:2] and \
                (set(low[max(0, a - 6):a]) & (LOSS_W_ALL | GAIN_W_ALL)) and not (set(right[:6]) & {"as", "than"}):
            # "she spends a quarter of her money", "loses 20% of them", "gives half of his cards to Ben"
            lw = set(low[max(0, a - 6):a])
            old = cur(own)
            part = old * v
            if lw & LOSS_W_ALL:
                s.add(new(own) == old - part)
                to = re.search(r"\bto ([a-z]+)", " ".join(low[b + 1:b + 10]))
                if to and to.group(1) in ver and to.group(1) != own:
                    o2 = cur(to.group(1))
                    s.add(new(to.group(1)) == o2 + part)
            else:
                s.add(new(own) == old + part)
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
    if "fixes" in PATTERNS:
        # the asked clause: from the question word, without a trailing if-clause
        qw = [i for i in range(prob["qstart"], len(low)) if low[i] in ("how", "what")]
        if qw:
            qt = " ".join(low[qw[-1]:])
            qt = re.split(r"\b(if|assuming|given that)\b", qt)[0]
    qt2 = re.sub(r"\b%ss?\b" % unit_words, " ", qt) if unit_words else qt
    if re.search(r"\b(each|per|every|average|percent|times|hours?|minutes?|days?|weeks?)\b", qt2):
        raise NoModel("question form")
    if len(things) > 1:
        raise NoModel("several things")
    qents = [e for e in st["qents"] if e in ver]
    spec = TARGET[0]
    if spec is None and TARGET_MODEL[0] is not None and "tlearn" in PATTERNS:
        spec = TARGET_MODEL[0](prob, qt, qents, list(ver))
    if spec is not None:
        return s, target_term(spec, qents, list(ver), ver, cur, qt, st)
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
        if qe is None and "noowner" in PATTERNS and list(ver) == ["_world"]:
            qe = "_world"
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
