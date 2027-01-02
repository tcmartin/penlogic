"""Maths formaliser on structure frames (nnstruct, structure-freeze-2, read-only copy in vendor/).

Every number in the story is a typed quantity (value, unit, kind, owner) read from the frames;
every fact becomes a linear equation over stock variables (one per owner, thing and version):

  have / be          stock(owner, thing) = n
  gain / lose        new stock = old stock + / - amount
  give X to Y        X loses, Y gains
  buy at a price     the buyer gains the things and loses count x price in money
  rate x duration    "$18 an hour" with "works 5 hours" (same clause, another clause of the same doer,
                     or the question's "in 5 days"), units converted
  share of a stock   "loses 20% of them", "gives half of his pencils to Jo": amount = p x current stock
  comparisons        "4 more than", "twice as many as", "half as many as" between owners' stocks

The question frame names the unknown (the filler marked wh): an owner's stock now or at the
start, the total over owners, or the amount of one kind of event. The answer counts only when
  * every number in the story was used by some fact (no number left over),
  * the linear facts force the asked value (exact elimination over the rationals),
  * the same reading survives number swaps: with the story's numbers changed, the formaliser
    builds the same facts and still forces a value (checked in forced_value).
Otherwise it refuses. forced_value(text) -> Fraction | None.
"""
import os
import random
import re
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "vendor", "nnstruct-freeze2"))
from nnstruct import frames as nn_frames  # noqa: E402

EXT = set()


class Refuse(Exception):
    pass


# --------------------------------------------------------------------------- lexicon (lemmas)

HAVE = {"have", "own", "possess", "hold", "contain", "keep", "carry", "store", "be", "start", "begin", "weigh",
        "measure"}
GIVE = {"give", "hand", "pass", "send", "lend", "loan", "pay", "donate", "sell", "deliver", "mail", "offer", "share",
        "award", "present", "tip", "feed", "return", "trade", "ship", "throw", "toss", "refund", "transfer",
        "give out", "hand out", "pass out", "give away", "split", "distribute"}
ACQUIRE = {"buy", "get", "receive", "find", "earn", "make", "bake", "pick", "collect", "win", "catch", "gather",
           "grow", "harvest", "save", "borrow", "obtain", "acquire", "purchase", "produce", "build", "create",
           "knit", "draw", "write", "add", "take", "gain", "score", "cook", "prepare", "plant", "raise", "rent",
           "hire", "adopt", "inherit", "accept", "steal", "grab", "fetch", "bring", "order", "download",
           "pick up", "sew", "paint", "fold", "carve", "brew", "crochet", "lay", "hatch", "bake up", "deposit"}
LOSE = {"lose", "eat", "spend", "use", "drink", "break", "drop", "waste", "consume", "spill", "sell", "give away",
        "donate", "throw away", "use up", "pay", "burn", "destroy", "discard", "remove", "release", "crack",
        "pop", "misplace", "devour", "tear", "ruin", "shed", "withdraw"}
ACTIVITY = {"read", "run", "walk", "swim", "jog", "drive", "ride", "bike", "travel", "hike", "type", "sing", "watch",
            "visit", "sort", "work", "practice", "study", "play", "dance", "sleep", "write", "wash", "mow", "clean",
            "paint", "fly", "skate", "climb", "jump", "bake", "cook", "knit", "sew", "do", "make", "produce", "earn",
            "spend", "charge", "sell", "pick", "fill", "plant", "lift", "exercise", "babysit", "teach"}
MONEY_UNITS = {"dollar", "$", "buck", "cent"}
TIME = {"second": Fraction(1, 60), "minute": Fraction(1), "hour": Fraction(60), "day": Fraction(1440),
        "week": Fraction(10080), "year": Fraction(525600)}
MEASURE = {"inch": ("inch", 1), "foot": ("inch", 12), "yard": ("inch", 36), "mile": ("mile", 1),
           "ounce": ("ounce", 1), "pound": ("ounce", 16), "cent": ("$", Fraction(1, 100)), "dollar": ("$", 1),
           "quart": ("quart", 1), "gallon": ("quart", 4), "pint": ("quart", Fraction(1, 2)),
           "gram": ("gram", 1), "kilogram": ("gram", 1000), "meter": ("cm", 100), "centimeter": ("cm", 1),
           "kilometer": ("cm", 100000), "liter": ("ml", 1000), "milliliter": ("ml", 1)}


def base_unit(u):
    """(base thing, factor) for a unit or thing name."""
    if u is None:
        return None, Fraction(1)
    u = u.lower()
    if u in ("$", "money", "cash"):
        return "$", Fraction(1)
    if u in TIME:
        return "time", TIME[u]
    if u.endswith("s") and u[:-1] in TIME:
        return "time", TIME[u[:-1]]
    if u in MEASURE:
        b, f = MEASURE[u]
        return b, Fraction(f)
    if u.endswith("s") and u[:-1] in MEASURE:
        b, f = MEASURE[u[:-1]]
        return b, Fraction(f)
    if u == "dozen":
        return None, Fraction(1)
    return u, Fraction(1)


# --------------------------------------------------------------------------- exact linear solver

class LinSys:
    def __init__(self):
        self.rows = []

    def eq(self, coeffs, const):
        self.rows.append(({k: Fraction(v) for k, v in coeffs.items() if v}, Fraction(const)))

    def value_of(self, target):
        vars_ = sorted({v for r, _ in self.rows for v in r} | set(target))
        idx = {v: i for i, v in enumerate(vars_)}
        M = []
        for r, c in self.rows:
            row = [Fraction(0)] * (len(vars_) + 1)
            for v, a in r.items():
                row[idx[v]] += a
            row[-1] = c
            M.append(row)
        piv, r0 = [], 0
        for col in range(len(vars_)):
            p = next((i for i in range(r0, len(M)) if M[i][col] != 0), None)
            if p is None:
                continue
            M[r0], M[p] = M[p], M[r0]
            pv = M[r0][col]
            M[r0] = [x / pv for x in M[r0]]
            for i in range(len(M)):
                if i != r0 and M[i][col] != 0:
                    f = M[i][col]
                    M[i] = [a - f * b for a, b in zip(M[i], M[r0])]
            piv.append(col)
            r0 += 1
        for row in M[r0:]:
            if all(x == 0 for x in row[:-1]) and row[-1] != 0:
                raise Refuse("inconsistent facts")
        t = [Fraction(0)] * (len(vars_) + 1)
        for v, a in target.items():
            t[idx[v]] += Fraction(a)
        val = Fraction(0)
        for k, col in enumerate(piv):
            if t[col] != 0:
                f = t[col]
                t = [a - f * b for a, b in zip(t, M[k][:-1] + [Fraction(0)])]
                val += f * M[k][-1]
        if any(x != 0 for x in t[:-1]):
            return None
        return val


# --------------------------------------------------------------------------- reading

def owner_of(f):
    if not f:
        return None
    h = (f.get("head") or "").lower()
    return h or None


def qkey(q):
    return (q.get("sent"), q.get("i"))


class World:
    """Stocks with versions, the linear system, and the facts read so far (for the signature)."""

    def __init__(self):
        self.S = LinSys()
        self.ver = {}
        self.first = {}
        self.sig = []
        self.nvar = 0
        self.events = []   # (kind, pred, owner, thing, term dict, const)
        self.stated = set()
        self.assumed = set()

    def fresh(self):
        self.nvar += 1
        return "?x%d" % self.nvar

    def cur(self, o, t):
        key = (o, t)
        if key not in self.ver:
            self.ver[key] = 0
            self.first[key] = "%s|%s|0" % key
        return "%s|%s|%d" % (o, t, self.ver[key])

    def set(self, o, t, term, const):
        key = (o, t)
        if key in self.stated or self.ver.get(key, 0) > 0:
            raise Refuse("stock stated twice")   # or stated after it changed: start or now is unclear
        self.stated.add(key)
        v = self.cur(o, t)
        co = {v: 1}
        for x, a in term.items():
            co[x] = co.get(x, 0) - a
        self.S.eq(co, const)

    def step(self, o, t, sign, term, const):
        if (o, t) not in self.ver and sign > 0:
            # a stock first met by gaining starts empty ("buys 4 boxes" -> has 4 boxes)
            self.S.eq({self.cur(o, t): 1}, 0)
            self.assumed.add((o, t))
        old = self.cur(o, t)
        self.ver[(o, t)] += 1
        new = self.cur(o, t)
        co = {new: 1, old: -1}
        for x, a in term.items():
            co[x] = co.get(x, 0) - sign * a
        self.S.eq(co, sign * const)


def amount_of(role):
    """(value, base thing) of a role's attached number, converted to base units."""
    if role is None or role.get("num") is None:
        return None, None
    u = role.get("unit") or role.get("head")
    if role.get("kind") == "money":
        u = "$"
    b, f = base_unit(u)
    return Fraction(str(role["num"])) * f, b


def thing_of(role):
    if role is None:
        return None
    u = role.get("unit") or role.get("head")
    if role.get("kind") == "money" or (role.get("head") or "").lower() in ("money", "dollar", "cash"):
        u = "$"
    return base_unit(u)[0]


def find_duration(f, frames_, per, qdur):
    """Quantity (in base units) of `per` for the rate in frame f: same clause, another clause of the same
    doer, or the question's duration. Returns (value, quantity keys used)."""
    pb, pf = base_unit(per)
    cands = []
    for g in [f] + [x for x in frames_ if x is not f]:
        if g is not f and owner_of(g["roles"].get("agent")) != owner_of(f["roles"].get("agent")):
            continue
        for q in g.get("quantities", []):
            ub, uf = base_unit(q.get("unit") or q.get("noun"))
            if q.get("kind") in ("duration", "count", "measure") and ub == pb and q.get("role") != "amount" and \
                    not (g is f and q.get("unit") == per and q.get("role") == "theme" and f["roles"].get("theme", {}).get("per")):
                cands.append((Fraction(str(q["value"])) * uf / pf, qkey(q), g))
        if cands:
            break
    if not cands and qdur is not None:
        v, u, k = qdur
        ub, uf = base_unit(u)
        if ub == pb:
            return v * uf / pf, [k], "question"
    if len(cands) != 1:
        return None, [], None
    return cands[0][0], [cands[0][1]], cands[0][2]


def formalise(text):
    fr = nn_frames(text)
    if not fr:
        raise Refuse("no frames")
    qf = None
    for f in reversed(fr):
        if any(r.get("wh") for r in f["roles"].values()):
            qf = f
            break
    if qf is None:
        # the parser did not mark a wh filler: take the last sentence's last frame and read the thing
        # from "how many X" / "how much (money)"
        last = max(f.get("sent", 0) for f in fr)
        qs_frames = [f for f in fr if f.get("sent", 0) == last]
        low_q = text.lower()[text.lower().rfind("how "):]
        m = re.match(r"how (many|much)\s+(?:more\s+|less\s+|fewer\s+)?([a-z]+)?", low_q)
        if not qs_frames or not m:
            raise Refuse("no question frame")
        qf = dict(qs_frames[-1])
        qf["roles"] = dict(qf["roles"])
        word = m.group(2) or ""
        if m.group(1) == "much" and (word in ("money", "did", "does", "do", "will", "would", "is", "was", "has", "had", "can", "") or
                                     word in ("in", "of")):
            qf["roles"]["amount"] = {"head": "money", "kind": "money", "unit": "dollar", "wh": True}
        else:
            w = word[:-1] if word.endswith("s") and not word.endswith("ss") else word
            qf["roles"]["theme"] = {"head": w, "unit": w, "kind": "count", "wh": True}
        fr = [f for f in fr if f is not qs_frames[-1]] + [qf]
    if re.search(r"\b(how many|how much)\b", text.lower()) is None:
        raise Refuse("question form")
    qs_low = text.lower()[text.lower().rfind("how "):]
    each_cost = re.match(r"how much (?:money )?(?:does|did|will|would|do) (?:each|one) ([a-z]+) cost\s*\??$", qs_low.strip())
    if each_cost:
        qs_low = "how much"
    need = re.match(r"how much more (?:money )?(?:does|did|will|would|do) ([a-z]+) (?:still )?need (?:to )?(?:buy|get|purchase|afford|pay for) (?:the|a|an|her|his|their|that|this) ([a-z]+) ?\??$", qs_low.strip())
    if need:
        qs_low = qs_low.replace(" more ", " ", 1).replace(" need ", " ", 1)
    diff = re.match(r"how (?:many|much) (more|fewer|less) (?:[a-z$]+ )*?(?:does|did|do|will|would|has|had|is|was) ([a-z]+)\b.*\bthan ([a-z]+)\b", qs_low)
    if diff:
        qs_low = qs_low.replace(" " + diff.group(1) + " ", " ", 1)
    if re.search(r"\b(more|less|fewer|need|needs|each|per|every|average|percent|times|additional|compared|difference|extra|instead|than)\b", qs_low):
        raise Refuse("question asks a difference, a need or a rate")
    low = text.lower()
    # rate phrases ("$18 a week", "3 times a day") are read by the parser; other calendar spans hide a number
    low_nr = re.sub(r"(\d[\d,.]*|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|twice|once))\s*(?:[a-z$%]+\s+){0,3}?(?:a|an|per|each|every)\s+(?:day|week|month|year|hour|minute)\b", " ", low)
    if re.search(r"\b(another|again|a month|a year|a week|a decade|back|round trip|returns?|returned|worth|up to|at least|at most|\d+-\w+|an hour|a day|a minute|a second|a dozen|dozens?|a pair|pairs? of|a couple|twice a|once a|each month|each year|every month|every year|weekly|daily|monthly|yearly|annually|fortnight|leap)\b", low_nr):
        raise Refuse("implicit quantity")
    for m in re.finditer(r"\bthan\s+(\w+)", text):
        w = m.group(1)
        if not (w[:1].isupper() or w.lower() in ("he", "she", "they", "him", "her", "them", "his", "their", "its", "it", "i", "me", "my", "we", "us", "our", "you", "your")):
            raise Refuse("comparison between things")
    story = [f for f in fr if f is not qf]
    W = World()
    used = set()
    allq = {}
    for f in fr:
        for q in f.get("quantities", []):
            if q.get("value") is not None:
                allq[qkey(q)] = q
    if not allq or len(allq) > 9:
        raise Refuse("numbers")
    # numbers the parser did not attach anywhere
    NUMW = r"\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|forty|fifty|sixty|hundred|thousand)\b"
    seen = len(re.findall(r"\d+(?:[.,]\d+)*", text)) + len(re.findall(NUMW, text.lower()))
    if seen > len(allq):
        raise Refuse("numbers not attached")
    # a duration in the question ("in 5 days") may feed a rate
    qdur = None
    for q in qf.get("quantities", []):
        if q.get("kind") == "duration":
            qdur = (Fraction(str(q["value"])), q.get("unit") or q.get("noun"), qkey(q))
    owners = []
    purchases = []
    earlier_agents = set()
    costs = {}
    contain = []
    rates = []
    prices = []
    open_rels = []
    evar = {}
    handled = set()
    if re.search(r"\btimes (more|less|fewer|as much more)\b", text.lower()):
        raise Refuse("times more")
    for f in story:
        ro = f["roles"]
        pred = f["pred"]
        base = pred.split()[0]
        ag = owner_of(ro.get("agent"))
        rc = owner_of(ro.get("recipient"))
        group = None
        at = (ro.get("agent") or {}).get("text") or ""
        if re.search(r"\band\b|,", at):
            parts = [x.strip() for x in re.split(r",\s*(?:and\s+)?|\s+and\s+", at) if x.strip()]
            if len(parts) < 2 or not all(re.fullmatch(r"[A-Z][a-z]+", x) for x in parts):
                raise Refuse("group agent")
            group = [x.lower() for x in parts]
        if re.search(r"\band\b", (ro.get("recipient") or {}).get("text") or ""):
            raise Refuse("group recipient")
        if ag in ("they", "we", "both", "each", "all", "everyone") or rc in ("they", "we", "them", "us", "each"):
            raise Refuse("group owner")
        for rn in ("agent", "recipient"):
            x = ro.get(rn)
            if x is not None and x.get("pron") and x.get("upos") != "PROPN" and owner_of(x) not in earlier_agents:
                raise Refuse("pronoun resolved to a common noun")
        if ag and not ro.get("agent", {}).get("pron"):
            earlier_agents.add(ag)
        if f.get("neg"):
            raise Refuse("negation")
        rels = f.get("relations") or []
        fq = [q for q in f.get("quantities", []) if q.get("value") is not None and qkey(q) not in used]
        # ---- comparisons between owners' stocks
        cmp_ = [r for r in rels if r["type"] in ("more", "times")]
        if cmp_:
            for r in cmp_:
                subj, than = (r.get("subject") or "").lower(), (r.get("than") or "").lower()
                thing = base_unit(r.get("thing"))[0] if r.get("thing") else thing_of(ro.get("theme"))
                if not subj or not than or thing is None or subj == than:
                    raise Refuse("comparison parts")
                doers = {owner_of(g["roles"].get("agent")) for g in fr} | {owner_of(g["roles"].get("recipient")) for g in fr}
                if subj not in doers or than not in doers:
                    raise Refuse("comparison between things, not owners")
                if (subj, thing) in W.ver and W.ver[(subj, thing)] > 0:
                    raise Refuse("comparison after a change")
                if base not in HAVE:
                    sign = -1 if (base in LOSE or pred in LOSE) else (+1 if (base in ACQUIRE or base in ACTIVITY or pred in ACQUIRE) else 0)
                    if sign == 0:
                        raise Refuse("comparison with unknown verb:" + pred)
                    for o in (subj, than):
                        if (o, thing) not in evar:
                            ev = W.fresh()
                            prior = [e for e in W.events if e[2] == o and e[3] == thing and e[1].split()[0] == base and not e[4]]
                            if len(prior) > 1:
                                raise Refuse("comparison with several earlier events")
                            if prior:
                                evar[(o, thing)] = [ev, True, sign, base]
                                W.S.eq({ev: 1}, prior[0][5])
                                continue
                            evar[(o, thing)] = [ev, False, sign, base]
                            W.step(o, thing, sign, {ev: 1}, 0)
                            W.events.append(("gain" if sign > 0 else "lose", pred, o, thing, {ev: 1}, Fraction(0)))
                    a, b = evar[(subj, thing)][0], evar[(than, thing)][0]
                else:
                    a, b = W.cur(subj, thing), W.cur(than, thing)
                if r["type"] == "more":
                    W.S.eq({a: 1, b: -1}, r["value"])
                else:
                    W.S.eq({a: 1, b: -r["value"]}, 0)
                W.sig.append(("cmp", r["type"]))
                for o in (subj, than):
                    if o not in owners:
                        owners.append(o)
            for q in fq:
                if q.get("role") in ("theme", "amount", None) and Fraction(str(q["value"])) in [r["value"] for r in cmp_]:
                    qb = "$" if q.get("kind") == "money" else base_unit(q.get("unit") or q.get("noun"))[0]
                    for r in cmp_:
                        tb = base_unit(r.get("thing"))[0] if r.get("thing") else None
                        if r["type"] == "more" and Fraction(str(q["value"])) == r["value"] and qb and tb and qb != tb and \
                                not (qb == "$" and tb in ("money", "$")):
                            raise Refuse("comparison number in another unit")
                    used.add(qkey(q))
            handled.update(id(r) for r in cmp_)
            if len(cmp_) > 1 and any(r["type"] == "more" for r in cmp_) and any(r["type"] == "times" for r in cmp_):
                raise Refuse("combined comparison")      # "5 less than half as many": one fact, not two
            if [q for q in fq if qkey(q) not in used]:
                raise Refuse("comparison clause with other numbers")
            continue
        # ---- shares of a stock
        share = None
        for rn in ("theme", "amount"):
            r = ro.get(rn)
            if r is not None and r.get("proportion") is not None:
                share = (rn, r)
        if share is not None:
            rn, r = share
            p = Fraction(str(r["proportion"])).limit_denominator(1000)
            o = (r.get("owner") or "").lower() or ag
            thing = thing_of(r)
            if not o or thing is None:
                raise Refuse("share parts")
            if (o, thing) not in W.ver:
                raise Refuse("share of an unknown stock")
            term = {W.cur(o, thing): p}
            for q in fq:
                if q.get("kind") == "percent" or (q.get("role") is None and Fraction(str(q["value"])) * (100 if q.get("kind") == "percent" else 1) in (p * 100,)):
                    used.add(qkey(q))
            kind = "give" if rc and rc != o and (base in GIVE or pred in GIVE) else (
                "lose" if base in LOSE or pred in LOSE or base in GIVE else ("gain" if base in ACQUIRE else None))
            if kind is None:
                raise Refuse("share with unknown verb:" + pred)
            if kind == "give":
                W.step(o, thing, -1, term, 0)
                W.step(rc, thing, +1, term, 0)
            else:
                W.step(o, thing, -1 if kind == "lose" else 1, term, 0)
            W.events.append((kind, pred, o, thing, term, Fraction(0)))
            W.sig.append(("share", kind))
            handled.update(id(x) for x in rels if x["type"] in ("percent", "fraction"))
            for x in (o, rc):
                if x and x not in owners:
                    owners.append(x)
            continue
        # ---- rates: a role with 'per'
        rate_role = None
        for rn in ("amount", "theme"):
            r = ro.get(rn)
            if r is not None and r.get("per") and r.get("num") is not None:
                rate_role = (rn, r)
        if rate_role is not None:
            rn, r = rate_role
            rv, rthing = amount_of(r)
            per = r["per"]
            th = ro.get("theme")
            # price per item with a count of items in the same clause: "buys 4 boxes at $3 each"
            if rn == "amount" and th is not None and th.get("num") is not None and base_unit(th.get("unit") or th.get("head"))[0] == base_unit(per)[0]:
                n, thing = amount_of(th)
                if len(fq) != 2:
                    raise Refuse("priced clause with other numbers")
                used.update(qkey(q) for q in fq)
                handled.update(id(x) for x in rels if x["type"] == "rate")
                if not ag:
                    raise Refuse("purchase without buyer")
                if base in ("buy", "purchase", "order", "rent", "get"):
                    W.step(ag, thing, +1, {}, n)
                    W.step(ag, "$", -1, {}, n * rv)
                    W.events.append(("gain", pred, ag, thing, {}, n))
                    W.events.append(("lose", "spend", ag, "$", {}, n * rv))
                elif base in ("sell",):
                    W.step(ag, thing, -1, {}, n)
                    W.step(ag, "$", +1, {}, n * rv)
                    W.events.append(("lose", pred, ag, thing, {}, n))
                    W.events.append(("gain", "earn", ag, "$", {}, n * rv))
                else:
                    raise Refuse("priced event:" + pred)
                W.sig.append(("price", base))
                if ag not in owners:
                    owners.append(ag)
                continue
            pb = base_unit(per)[0]
            if pb != "time" and rn == "theme":
                hold = [o for (o, t) in W.ver if t == pb and not o.startswith("?")]
                if len(hold) != 1:
                    raise Refuse("container without one owner")
                o = hold[0]
                contain.append((o, pb, rthing, rv, pred))
                used.update(qkey(q) for q in fq if q.get("role") == rn)
                handled.update(id(x) for x in rels if x["type"] == "rate")
                W.sig.append(("contain", rthing))
                continue
            if pb != "time" and rn == "amount":
                prices.append((f, rv, pb))
                used.update(qkey(q) for q in fq if q.get("role") == rn)
                handled.update(id(x) for x in rels if x["type"] == "rate")
                W.sig.append(("price-open", pb))
                continue
            dur, dkeys, dsrc = find_duration(f, story, per, qdur)
            if dur is None:
                rates.append((f, r, rv, rthing, per))
                for q in fq:
                    if qkey(q) == qkey(next((x for x in fq if x.get("role") == rn), {})):
                        used.add(qkey(q))
                W.sig.append(("rate-open", rthing))
                open_rels.append([x for x in rels if x["type"] == "rate"])
                continue
            used.update(dkeys)
            used.update(qkey(q) for q in fq if q.get("role") == rn)
            handled.update(id(x) for x in rels if x["type"] == "rate")
            if dsrc is not f and dsrc != "question" and dsrc is not None:
                used.update(qkey(q) for q in dsrc.get("quantities", []) if q.get("kind") == "duration")
            if not ag:
                raise Refuse("rate without doer")
            kind = "lose" if base in LOSE or base in ("spend", "pay") else "gain"
            W.step(ag, rthing, +1 if kind == "gain" else -1, {}, rv * dur)
            W.events.append((kind, pred, ag, rthing, {}, rv * dur))
            W.sig.append(("rate", kind, rthing))
            if ag not in owners:
                owners.append(ag)
            continue
        # ---- plain quantities
        th, am = ro.get("theme"), ro.get("amount")
        main = th if th is not None and th.get("num") is not None else (am if am is not None and am.get("num") is not None else None)
        if main is None:
            # a clause with only a duration may have been used by a rate
            if all(qkey(q) in used for q in f.get("quantities", [])):
                continue
            dq = [q for q in fq if q.get("kind") == "duration"]
            if dq and base in ACTIVITY:
                continue      # left for the unused-number check
            continue
        n, thing = amount_of(main)
        if thing is None:
            raise Refuse("thing")
        mk = [qkey(q) for q in fq if q.get("role") in ("theme", "amount") and Fraction(str(q["value"])) == Fraction(str(main["num"]))]
        if not mk:
            continue
        used.add(mk[0])
        if ag and (ag, thing) in evar and not evar[(ag, thing)][1] and base == evar[(ag, thing)][3]:
            evar[(ag, thing)][1] = True
            W.S.eq({evar[(ag, thing)][0]: 1}, n)
            W.sig.append(("bind", thing))
            continue
        if group is not None:
            if base not in HAVE or rc:
                raise Refuse("group event")
            if [q for q in fq if qkey(q) not in used]:
                raise Refuse("group clause with other numbers")
            co = {}
            for o in group:
                co[W.cur(o, thing)] = 1
                if o not in owners:
                    owners.append(o)
            W.S.eq(co, n)
            W.sig.append(("group", thing))
            continue
        if base in HAVE and not rc:
            if not ag:
                loc = ro.get("location") or ro.get("goal")
                ag = "@" + owner_of(loc) if loc else None
            if not ag:
                raise Refuse("have without owner")
            W.set(ag, thing, {}, n)
            kind = "have"
        elif rc and ag and ag != rc and (base in GIVE or pred in GIVE):
            W.step(ag, thing, -1, {}, n)
            W.step(rc, thing, +1, {}, n)
            kind = "give"
        elif base in LOSE or pred in LOSE or (base in GIVE and not rc and base not in ("share", "split", "trade", "return", "feed")):
            if not ag:
                raise Refuse("no doer")
            W.step(ag, thing, -1, {}, n)
            kind = "lose"
        elif base in ACQUIRE or pred in ACQUIRE:
            if not ag:
                raise Refuse("no doer")
            if thing == "$" and base in ("buy", "purchase", "order", "rent", "hire", "get") and main is am:
                W.step(ag, thing, -1, {}, n)      # "buys $3 worth of candy" spends the money
                kind = "lose"
            else:
                W.step(ag, thing, +1, {}, n)
                kind = "gain"
        elif base in ACTIVITY:
            if not ag:
                raise Refuse("no doer")
            W.step(ag, thing, +1, {}, n)
            kind = "do"
        else:
            raise Refuse("unhandled predicate:" + pred)
        # the money side of a purchase with a total price
        if am is not None and main is th and am.get("num") is not None and not am.get("per"):
            mv, _ = amount_of(am)
            ak = [qkey(q) for q in fq if q.get("role") == "amount"]
            used.update(ak)
            if base in ("buy", "purchase", "order", "rent"):
                W.step(ag, "$", -1, {}, mv)
                purchases.append((thing, n, mv))
            elif base == "sell":
                W.step(ag, "$", +1, {}, mv)
            else:
                raise Refuse("money with:" + pred)
        W.events.append((kind, pred, ag, thing, {}, n))
        W.sig.append((kind, thing))
        for x in rels:
            if x["type"] == "rate" and id(x) not in handled and base_unit(x.get("per"))[0] == thing and kind in ("have", "gain"):
                xt = base_unit("$" if x.get("unit") in MONEY_UNITS else x.get("unit"))[0]
                xv = Fraction(x["value"])
                ks = [qkey(q) for q in fq if qkey(q) not in used and Fraction(str(q["value"])) == xv]
                if not ks or xt is None:
                    raise Refuse("rate in a count clause")
                used.add(ks[0])
                handled.add(id(x))
                contain.append((ag, thing, xt, xv, pred))
                W.sig.append(("contain", xt))
        for o in (ag, rc):
            if o and o not in owners:
                owners.append(o)
    # ---- question
    qro = qf["roles"]
    whr = next(k for k, v in qro.items() if v.get("wh"))
    wf = qro[whr]
    if whr not in ("theme", "amount", "agent"):
        raise Refuse("question role " + whr)
    qthing = thing_of(wf)
    if whr == "amount" or (wf.get("head") or "").lower() in ("much",) and whr in ("amount", "theme"):
        qthing = "$" if any(t == "$" for (_, t) in W.ver) else qthing
    qowner = owner_of(qro.get("agent")) if whr != "agent" else None
    qpred = qf["pred"].split()[0]
    qtext = text[text.rfind(".", 0, max(0, len(text) - 2)) + 1:].lower() if "." in text else text.lower()
    together = bool(re.search(r"\b(together|in total|altogether|combined|in all|total|both|all)\b", qtext))
    start = bool(re.search(r"\b(at first|initially|originally|in the beginning|to begin with|at the start|start(ed)? with|begin with)\b", qtext))
    qfac = Fraction(1)
    if qthing is not None:
        b, qfac = base_unit(wf.get("unit") or wf.get("head"))
        if b == "time" or b in ("inch", "ounce", "quart", "gram", "cm", "ml"):
            qthing = b
        else:
            qfac = Fraction(1)
    # open rates answered by the question's duration
    for (f, r, rv, rthing, per) in rates:
        if qdur is not None:
            v, u, k = qdur
            ub, uf = base_unit(u)
            pb, pf = base_unit(per)
            if ub == pb:
                used.add(k)
                ag = owner_of(f["roles"].get("agent"))
                W.step(ag, rthing, +1, {}, rv * v * uf / pf)
                W.events.append(("gain", f["pred"], ag, rthing, {}, rv * v * uf / pf))
    if qdur is not None and rates and len(rates) == len(open_rels):
        for rs in open_rels:
            handled.update(id(x) for x in rs)
    # containers hold their contents at question time: "15 classes, 20 students per class, 5 more classes"
    for (o, ct, xt, xv, pred) in contain:
        if any(e[3] == xt and e[4] for e in W.events):
            raise Refuse("container contents also shared")
        term = {W.cur(o, ct): xv}
        W.step(o, xt, +1, term, 0)
        W.events.append(("gain", pred, o, xt, term, Fraction(0)))
    # prices stated apart from the purchase: "Apples cost $2 each. Jo buys 5 apples."
    need_price = None
    for (f, rv, pb) in prices:
        if need and base_unit(need.group(2))[0] == pb:
            if need_price is not None:
                raise Refuse("two prices for the needed thing")
            need_price = rv
            continue
        buys = [e for e in W.events if e[3] == pb and e[0] == "gain" and e[1].split()[0] in ("buy", "purchase", "order", "get")]
        if len(buys) != 1 or buys[0][4]:
            raise Refuse("price without one purchase")
        e = buys[0]
        W.step(e[2], "$", -1, {}, rv * e[5])
        W.events.append(("lose", "spend", e[2], "$", {}, rv * e[5]))
    left = set(allq) - used - {qkey(q) for q in qf.get("quantities", []) if qdur is not None and qkey(q) == qdur[2]}
    # numbers in the question that no rate used
    if set(allq) - used:
        k = sorted(set(allq) - used)[0]
        q = allq[k]
        owner_f = next((f for f in fr if any(qkey(x) == k for x in f.get("quantities", []))), None)
        raise Refuse("unused numbers:%s/%s/%s" % (owner_f["pred"] if owner_f else "-", q.get("role"), q.get("kind")))
    for f in story:
        for r in f.get("relations") or []:
            if id(r) not in handled:
                raise Refuse("relation not used:" + r["type"])
    low = text.lower()
    if re.search(r"\b(twice|half|double|triple|thrice|times|quarter|third)\b|%|\bpercent", low) and not handled:
        raise Refuse("multiplier word without a relation")
    n_mult = len(re.findall(r"\b(twice|half|double|doubled|triple|tripled|thrice|quarter|third|times)\b|%|\bpercent\b", low))
    n_mrel = sum(1 for f in story for r in f.get("relations") or [] if r["type"] in ("times", "percent", "fraction"))
    if n_mult > n_mrel:
        raise Refuse("more multiplier words than relations")
    n_than = len(re.findall(r"\b(more|less|fewer|older|younger|taller|shorter|heavier|lighter|longer|cheaper)\b[^.?!]*?\bthan\b", low[:low.rfind("how ")] if "how " in low else low))
    if n_than > sum(1 for f in story for r in f.get("relations") or [] if r["type"] == "more"):
        raise Refuse("comparison words without a relation")
    if re.search(r"\b(more|less|fewer) than (twice|half|double|triple|thrice|\w+ times)\b", low):
        raise Refuse("combined comparison")
    if qthing is None:
        raise Refuse("question thing")
    things = {t for (_, t) in W.ver}
    if qthing not in things:
        cands = [t for t in things if t.startswith(qthing[:4]) or qthing.startswith(t[:4])]
        if len(cands) == 1:
            qthing = cands[0]
        else:
            raise Refuse("question thing not in story")
    sig = tuple(W.sig) + (("q", qpred, whr, together, start),)
    event_q = qpred not in HAVE and qpred not in ("leave", "remain", "be") and not re.search(r"\b(left|remain|now|have|has)\b", qtext)
    if each_cost:
        t = base_unit(each_cost.group(1).rstrip("s") if each_cost.group(1).endswith("s") and not each_cost.group(1).endswith("ss") else each_cost.group(1))[0]
        ps = [p_ for p_ in purchases if p_[0] == t]
        if len(ps) != 1 or len(purchases) != 1 or len(W.events) != 1 or ps[0][1] == 0:
            raise Refuse("each-cost parts")
        return ps[0][2] / ps[0][1], sig + (("each-cost",),)
    if need:
        o = need.group(1)
        if need_price is None or (o, "$") not in W.ver or start or together:
            raise Refuse("need parts")
        val = W.S.value_of({W.cur(o, "$"): 1})
        if val is None:
            return None, sig
        val = need_price - val
        return (val if val > 0 else None), sig + (("need",),)
    if diff:
        a_o, b_o = diff.group(2), diff.group(3)
        if (a_o, qthing) not in W.ver or (b_o, qthing) not in W.ver or start:
            raise Refuse("difference owners")
        if event_q:
            tg, c = {}, Fraction(0)
            for o, sg in ((a_o, 1), (b_o, -1)):
                sel = [e for e in W.events if e[3] == qthing and e[2] == o and e[1].split()[0] == qpred]
                if not sel:
                    raise Refuse("difference of events without events")
                for e in sel:
                    for v, a in e[4].items():
                        tg[v] = tg.get(v, 0) + sg * a
                    c += sg * e[5]
            val = W.S.value_of(tg) if tg else Fraction(0)
            val = None if val is None else val + c
        else:
            val = W.S.value_of({W.cur(a_o, qthing): 1, W.cur(b_o, qthing): -1})
        if val is None:
            return None, sig
        if diff.group(1) != "more":
            val = -val
        return (val / qfac if val > 0 else None), sig + (("diff",),)
    if event_q:
        sel = [e for e in W.events if e[3] == qthing and (e[1].split()[0] == qpred or qpred in ("spend", "earn", "make") and e[0] in ("lose", "gain")) and
               (qowner is None or e[2] == qowner)]
        if qpred in ("spend", "pay", "use", "eat", "lose"):
            sel = [e for e in sel if e[0] in ("lose", "give")]
        if qpred in ("earn", "make", "get", "receive", "collect", "save"):
            sel = [e for e in sel if e[0] in ("gain", "do")]
        if not sel:
            raise Refuse("event question without events")
        kinds = {e[0] for e in W.events if e[3] == qthing and (qowner is None or e[2] == qowner)}
        if qthing == "$" and "gain" in kinds and ("lose" in kinds or "give" in kinds):
            raise Refuse("money in and out")
        tgt, c = {}, Fraction(0)
        for e in sel:
            for v, a in e[4].items():
                tgt[v] = tgt.get(v, 0) + a
            c += e[5]
        val = W.S.value_of(tgt) if tgt else Fraction(0)
        if val is None:
            return None, sig
        return (val + c) / qfac, sig
    if qowner and not together and (qowner, qthing) not in W.ver:
        raise Refuse("question owner not in story")
    qat = (qro.get("agent") or {}).get("text") or ""
    if together and re.search(r"\band\b", qat):
        ows = [x.strip().lower() for x in re.split(r",\s*(?:and\s+)?|\s+and\s+", qat) if x.strip()]
        if any((o, qthing) not in W.ver for o in ows):
            raise Refuse("question group not in story")
    elif together:
        ows = [o for o in owners if (o, qthing) in W.ver and o in earlier_agents]
        if any((o, qthing) in W.ver and o not in earlier_agents for o in owners):
            raise Refuse("together with passive owners")
    else:
        ows = [qowner] if qowner and (qowner, qthing) in W.ver else [o for o in owners if (o, qthing) in W.ver]
    if not together and len(ows) != 1:
        raise Refuse("question owner")
    tgt = {}
    if start and any((o, qthing) in W.assumed for o in ows):
        raise Refuse("start asked but assumed empty")
    for o in ows:
        v = W.first[(o, qthing)] if start else W.cur(o, qthing)
        tgt[v] = tgt.get(v, 0) + 1
    val = W.S.value_of(tgt)
    return (None if val is None else val / qfac), sig


NUM_TOKEN = re.compile(r"(?<![\w.])(\$?)(\d+)(?![\w.,]\d)")


def swap_numbers(text, rnd):
    """Change every whole number (not inside a decimal) by a small amount, keeping its size."""
    def rep(m):
        v = int(m.group(2))
        if v <= 1 or v in (100,) or 1900 <= v <= 2100:
            return m.group(0)
        nv = v + rnd.choice([-1, 1]) * max(1, v // 5) if v > 3 else v + rnd.choice([1, 2])
        return m.group(1) + str(max(2, nv))
    return NUM_TOKEN.sub(rep, text)


def forced_value(text, swaps=2):
    try:
        val, sig = formalise(text)
    except Refuse:
        return None
    except (KeyError, IndexError, ValueError, ZeroDivisionError, TypeError, AttributeError, StopIteration):
        return None
    if val is None or val < 0 or val.denominator != 1:
        return None
    if "noswap" in EXT:
        return val
    rnd = random.Random(hash(text) & 0xffff)
    for _ in range(swaps):
        t2 = swap_numbers(text, rnd)
        if t2 == text:
            continue
        try:
            v2, s2 = formalise(t2)
        except Exception:
            return None
        if v2 is None or s2 != sig:
            return None      # the reading depends on the particular numbers
    return val


def why(text):
    try:
        val, sig = formalise(text)
        return "value %s sig %s" % (val, sig)
    except Refuse as e:
        return "refuse " + str(e)
    except Exception as e:
        return "error %s %s" % (type(e).__name__, e)
