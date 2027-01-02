"""Role-based formaliser for grade-school word problems.

Reads the problem through nnstruct frames (who did what to whom, how many) instead of
wording patterns. Each frame that moves or states a quantity becomes an *event* with an
amount term (a known number or an unknown). Comparisons ("4 more than", "twice as many
as", "half as many as") tie an event's amount to an earlier event of the owner they
name. Events then change stock variables stock[owner, thing, version] (has / gives /
receives / gains / loses). Prices with "each" multiply out. The formaliser answers
only when the linear facts force the asked quantity (exact rational elimination) and
every number in the problem was used; otherwise it refuses.

forced_value(question) -> Fraction or None
"""
import os
import re
import sys
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nnstruct.pipeline import parse
from nnstruct.roles import Tree, frames_from_trees, num_value, NUMWORDS, MONEY_WORDS, coref

GIVE = {"give", "hand", "pass", "send", "lend", "loan", "pay", "donate", "sell", "deliver", "mail", "offer", "share",
        "award", "present", "tip", "feed", "return", "trade", "ship", "throw", "toss", "refund", "transfer",
        "give out", "hand out", "pass out"}
GAIN = {"buy", "get", "receive", "find", "earn", "make", "bake", "pick", "collect", "win", "catch", "gather", "grow",
        "harvest", "save", "borrow", "obtain", "acquire", "purchase", "produce", "build", "create", "knit", "draw",
        "write", "add", "take", "gain", "score", "cook", "prepare", "plant", "raise", "rent", "hire", "adopt",
        "inherit", "accept", "steal", "grab", "fetch", "bring", "order", "download", "pick up", "sew", "paint",
        "fold", "carve", "brew", "crochet", "read", "sell", "lay", "hatch", "mow", "wash", "solve", "answer",
        "complete", "do", "run", "walk", "swim", "jog", "drive", "ride", "bike", "travel", "hike", "shoot", "eat",
        "drink", "spend", "use", "lose", "give", "pay", "type", "sing", "watch", "visit", "sort", "see", "count",
        "bake up", "put", "place", "stack", "pack", "fill", "load", "deliver", "catch up", "clean", "sew up"}
# events that lower the doer's stock
LOSE = {"lose", "eat", "spend", "use", "drink", "break", "drop", "waste", "consume", "spill", "sell", "give away",
        "donate", "throw away", "use up", "pay", "burn", "lend", "destroy", "discard", "remove", "release", "crack",
        "pop", "return", "trade", "misplace", "devour", "tear", "ruin", "shed", "give", "hand out", "give out",
        "pass out", "feed", "mail", "send", "ship", "throw", "toss"}
# events that raise the doer's stock (others are neutral activity counts)
ACQUIRE = {"buy", "get", "receive", "find", "earn", "make", "bake", "pick", "collect", "win", "catch", "gather",
           "grow", "harvest", "save", "borrow", "obtain", "acquire", "purchase", "produce", "build", "create",
           "knit", "draw", "write", "add", "take", "gain", "score", "cook", "prepare", "plant", "raise", "rent",
           "hire", "adopt", "inherit", "accept", "steal", "grab", "fetch", "bring", "order", "download", "pick up",
           "sew", "paint", "fold", "carve", "brew", "crochet", "lay", "hatch", "bake up"}
HAVE = {"have", "own", "possess", "hold", "contain", "keep", "carry", "store", "be", "have left", "start"}
COMP_FACTOR = {"twice": 2, "double": 2, "triple": 3, "thrice": 3, "half": Fraction(1, 2), "third": Fraction(1, 3),
               "quarter": Fraction(1, 4), "fourth": Fraction(1, 4), "fifth": Fraction(1, 5), "tenth": Fraction(1, 10)}


class Refuse(Exception):
    pass


def numbers_in(trees):
    """Quantity tokens (digits or number words) in the text: (sent, i) -> value."""
    out = {}
    for T in trees:
        for w in T.w:
            l = w.form.lower()
            if w.upos == "NUM" or re.fullmatch(r"\$?\d[\d,]*(\.\d+)?%?", w.form):
                from nnstruct.quantity import number as _qn
                v = num_value(w) if not w.form.endswith("%") else _qn(w)
                if v is not None:
                    out[(w.sent, w.i)] = Fraction(str(v))
            elif l in ("dozen", "twice", "half", "double", "triple", "thrice", "third", "quarter", "fourth", "fifth", "tenth"):
                out[(w.sent, w.i)] = Fraction(str(NUMWORDS.get(l, 0) or 0)) if l in NUMWORDS else Fraction(0)
    return out


class LinSys:
    """Linear equations over named variables, solved exactly."""

    def __init__(self):
        self.rows = []

    def eq(self, coeffs, const):
        """sum(coef * var) = const"""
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
                raise Refuse("inconsistent")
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


def owner_key(f):
    return (f.get("head") or "").lower() if f else None


def thing_key(f):
    h = (f.get("head") or "").lower() if f else ""
    if h in MONEY_WORDS or h in ("$", "dollar"):
        return "$"
    return h


def split_question(text):
    """(narrative, question). The question is the last sentence ending in '?'; a leading
    'If ...,' condition moves to the narrative."""
    text = re.sub(r"\s+", " ", text.strip())
    sents = re.split(r"(?<=[.?!])\s+", text)
    q = [s for s in sents if s.endswith("?")]
    if not q:
        raise Refuse("no question")
    qs = q[-1]
    rest = [s for s in sents if s is not qs]
    m = re.match(r"(?i)^(if|after|when|since|given that)\s+(.+?),\s*(how|what)\b(.*)$", qs)
    if m:
        cond = m.group(2).strip()
        rest.append(cond[0].upper() + cond[1:] + ".")
        qs = m.group(3) + m.group(4)
    m = re.match(r"(?i)^(.+?),\s*(how (?:many|much)\b.*)$", qs)
    if m and not re.match(r"(?i)how", qs):
        rest.append(m.group(1)[0].upper() + m.group(1)[1:] + ".")
        qs = m.group(2)
    return " ".join(rest), qs


class Event:
    def __init__(self, kind, pred, agent, recip, thing, term, const, sent, toks):
        self.kind, self.pred, self.agent, self.recip, self.thing = kind, pred, agent, recip, thing
        self.term, self.const, self.sent, self.toks = term, const, sent, toks

    def amount(self):
        """linear expression of the amount: (dict var->coef, const)"""
        return dict(self.term), self.const


def mention_numbers(T, i):
    """Number tokens inside the noun phrase headed by i."""
    out = []
    w = T[i]
    if w.upos == "NUM":
        out.append((w.sent, w.i))
    for c in T.children(i):
        if c.deprel in ("nummod", "nummod:gov", "compound") and (c.upos == "NUM" or re.fullmatch(r"\d[\d,.]*", c.form)):
            out.append((c.sent, c.i))
            out += [(g.sent, g.i) for g in T.children(c.i) if g.upos == "NUM"]
        elif c.upos == "NUM" and c.deprel not in ("nmod", "obl"):
            out.append((c.sent, c.i))
        elif c.upos in ("SYM",) and c.form in "$£€":
            out += [(g.sent, g.i) for g in T.children(c.i) if g.upos == "NUM"]
        elif c.form.lower() == "dozen":
            out.append((c.sent, c.i))
            out += [(g.sent, g.i) for g in T.children(c.i) if g.upos == "NUM"]
    return out


def comparison(T, fr, ants):
    """Find 'N more/fewer THING than X', 'twice/N times as many as X', 'half as many as X',
    'a third of what X did' in the frame's sentence after the verb.
    Returns (kind, value, ref owner, tokens) or None. kind: 'diff' (+/-) or 'factor'."""
    allowed = set(T.subtree(fr["i"]))
    for c in T.children(fr["i"]):
        if c.deprel in ("conj", "parataxis", "ccomp", "acl:relcl", "csubj") or (
                c.deprel.startswith("advcl") and not any(m.form.lower() in ("as", "than") for m in T.children(c.i, "mark"))):
            allowed -= set(T.subtree(c.i))
    up = T[fr["i"]]
    for _ in range(2):
        if up.deprel not in ("xcomp",) or not up.head:
            break
        up = T[up.head]
        for c in T.children(up.i):
            if c.deprel.startswith("advcl") and any(m.form.lower() in ("as", "than") for m in T.children(c.i, "mark")):
                allowed |= set(T.subtree(c.i))
    words = T.w
    low = [w.form.lower() if w.i in allowed else "<x>" for w in words]
    n = len(words)
    for k in range(n):
        if low[k] in ("than",) and k > 0:
            j = k - 1
            # walk back over the thing noun and 'more/fewer/less'
            sign = None
            for b in range(k - 1, max(-1, k - 5), -1):
                if low[b] in ("more", "longer", "older", "taller", "heavier", "extra", "bigger", "higher", "greater"):
                    sign = 1; j = b; break
                if low[b] in ("fewer", "less", "younger", "shorter", "lighter", "smaller", "lower"):
                    sign = -1; j = b; break
            if sign is None:
                continue
            numk = None
            for b in range(j - 1, max(-1, j - 4), -1):
                if words[b].upos == "NUM" or re.fullmatch(r"\$?\d[\d,.]*", words[b].form):
                    numk = b; break
                if low[b] in ("$",):
                    continue
            if numk is None:
                continue
            ref = ref_owner(T, k + 1, ants)
            if ref is None:
                continue
            if any(low[e] in ("and", "or", ",") for e in range(k + 2, min(n, k + 4))) and any(
                    words[e].upos in ("PROPN", "PRON") for e in range(k + 3, min(n, k + 5))):
                raise Refuse("coordinated reference")
            v = num_value(words[numk], T)
            if v is None:
                continue
            return ("diff", sign * Fraction(str(v)), ref, [(words[numk].sent, words[numk].i)])
        if low[k] == "as" and k + 2 < n and low[k + 1] in ("many", "much", "long", "far", "old", "tall"):
            # find 'as' closing the comparison
            end = next((e for e in range(k + 2, min(n, k + 8)) if low[e] == "as"), None)
            if end is None:
                continue
            fac, toks = None, []
            b = k - 1
            if b >= 0 and low[b] in COMP_FACTOR:
                fac = Fraction(COMP_FACTOR[low[b]]); toks = [(words[b].sent, words[b].i)]
            elif b >= 1 and low[b] in ("times",) and (words[b - 1].upos == "NUM" or num_value(words[b - 1]) is not None):
                fac = Fraction(str(num_value(words[b - 1]))); toks = [(words[b - 1].sent, words[b - 1].i)]
            elif b >= 0 and low[b] == "twice":
                fac = Fraction(2); toks = [(words[b].sent, words[b].i)]
            if fac is None:
                if b >= 0 and low[b] in ("half",):
                    fac = Fraction(1, 2); toks = [(words[b].sent, words[b].i)]
                else:
                    continue
            ref = ref_owner(T, end + 1, ants)
            if ref is None:
                continue
            return ("factor", fac, ref, toks)
    return None


def ref_owner(T, start, ants):
    for k in range(start, min(len(T.w), start + 4)):
        w = T.w[k]
        if w.upos == "PROPN":
            return w.form.lower()
        if w.upos == "PRON" and (w.sent, w.i) in ants:
            return (ants[(w.sent, w.i)].get("head") or "").lower()
        if w.upos == "NOUN":
            return w.lemma.lower()
    return None


def each_rate(T, fr):
    """True when the frame's amount is a per-item price ('$2 each', 'at $3 apiece', '$5 per pen')."""
    am = fr["roles"].get("amount")
    if not am or am.get("sent") != fr["sent"]:
        return False
    i = am["i"]
    span = [i] + [c.i for c in T.children(i)]
    for k in span + [i + 1, i + 2]:
        if 1 <= k <= len(T.w) and T[k].form.lower() in ("each", "apiece", "per", "a piece", "every"):
            return True
    return False


def solve(text):
    narrative, qs = split_question(text)
    trees = [Tree(s) for s in parse(narrative, repair=True) if s]
    if not trees:
        raise Refuse("empty")
    if re.search(r"/\d|\bratio\b|\baverage\b|\brate\b|\btimes (more|less|fewer)\b|\bprofit\b|\bchange\b|\bremainder\b|\bdiscount\b|\binterest\b|\btax\b|\boff\b|\bincrease|\bdecrease|\bmore\b.*%|%.*\bmore\b", text):
        raise Refuse("percent/fraction/rate not handled")
    units = set(re.findall(r"\b(hours?|minutes?|seconds?|days?|weeks?|months?|years?|miles?|feet|foot|inch(?:es)?|meters?|pounds?|ounces?|gallons?|cups?|kilograms?|grams?|liters?)\b", text.lower()))
    if units:
        raise Refuse("units not handled")
    frames = frames_from_trees(trees)
    ants = coref(trees)
    nums = numbers_in(trees)
    if not nums or len(nums) > 8:
        raise Refuse("numbers")
    tree_of = {T.w[0].sent: T for T in trees}
    used = set()
    events = []
    price = {}
    groups = []
    owners = []
    nvar = [0]

    def fresh():
        nvar[0] += 1
        return "?x%d" % nvar[0]

    for fr in frames:
        T = tree_of[fr["sent"]]
        pred = fr["pred"]
        base = pred.split()[0]
        ro = fr["roles"]
        ag = owner_key(ro.get("agent"))
        rc = owner_key(ro.get("recipient"))
        th = ro.get("theme")
        am = ro.get("amount")
        if fr["neg"]:
            raise Refuse("negation")
        qty, thing, toks = None, None, []
        if th is not None and th.get("num") is not None:
            qty = Fraction(str(th["num"])); thing = thing_key(th)
            toks = mention_numbers(T, th["i"]) if th.get("sent") == fr["sent"] else []
        elif am is not None and am.get("num") is not None and not (th is not None and each_rate(T, fr)):
            qty = Fraction(str(am["num"])); thing = "$"
            toks = mention_numbers(T, am["i"]) if am.get("sent") == fr["sent"] else []
        elif th is not None:
            thing = thing_key(th)
        prop = th.get("proportion") if th is not None and th.get("num") is None else None
        comp = comparison(T, fr, ants)
        if qty is None and thing is None and comp is None:
            continue
        if comp is not None and thing is None and th is None:
            thing = None   # elliptical: "as many as Ben did" -> same thing as the reference
        toks = [k for k in toks if k in nums and k not in used]
        if qty is not None and not toks:
            toks = [k for k, v in nums.items() if k[0] == fr["sent"] and v == qty and k not in used][:1]
            if not toks:
                continue      # the number belongs to another frame (shared argument)
        used.update(toks)
        if comp is not None:
            used.update(comp[3])
            x = fresh()
            term, const = {x: 1}, Fraction(0)
        elif prop is not None:
            p_ = Fraction(str(prop)).limit_denominator(1000)
            ptok = [k for k, v in nums.items() if k[0] == fr["sent"] and k not in used and (v == p_ or v == p_ * 100)]
            if not ptok:
                raise Refuse("proportion token")
            used.add(ptok[0])
            term, const = {"@stock": p_}, Fraction(0)
        elif qty is not None:
            term, const = {}, qty
        else:
            x = fresh()
            term, const = {x: 1}, Fraction(0)
        if base in ("cost", "sell for", "charge") and th is not None and am is not None and am.get("num") is not None and (ag is None or base == "cost"):
            price[thing_key(th)] = Fraction(str(am["num"]))
            atoks = [k for k in mention_numbers(T, am["i"]) if k in nums and k not in used] or \
                [k for k, v in nums.items() if k[0] == fr["sent"] and v == Fraction(str(am["num"])) and k not in used][:1]
            used.update(atoks)
            for k in toks:
                used.discard(k)
            continue
        if base in HAVE and not rc and not ag:
            loc = ro.get("location") or ro.get("goal")
            if base == "be" and loc is not None:
                ag = "@" + owner_key(loc)
        if base in HAVE and not rc:
            kind = "have"
        elif rc and ag and ag != rc and (base in GIVE | {"sell", "pay", "lend"} or fr["event"] in ("transfer",)):
            kind = "give"     # canonical roles: the agent gave, the recipient got
        elif base in LOSE or pred in LOSE:
            kind = "lose"
        elif base in ACQUIRE or pred in ACQUIRE:
            kind = "gain"
        elif base in GAIN or pred in GAIN:
            kind = "do"
        else:
            raise Refuse("unhandled predicate:" + pred)
        agf = ro.get("agent")
        if agf is not None and (agf.get("pron") in ("they", "we") or (agf.get("head") or "").lower() in ("they", "we")):
            sent_low = " ".join(w.form.lower() for w in T.w)
            if re.search(r"\b(altogether|in total|together|in all|combined|total)\b", sent_low):
                groups.append((pred, thing, term, const))
                continue
            raise Refuse("plural doer")
        if not ag and kind != "have":
            raise Refuse("no doer")
        if kind == "have" and not ag:
            raise Refuse("have without owner")
        ev = Event(kind, pred, ag, rc, thing, term, const, fr["sent"], toks)
        ev.comp = comp
        ev.theme_count = th.get("num") if th is not None else None
        # money side of a purchase with a per-item price: spend count x price
        if am is not None and th is not None and th.get("num") is not None and each_rate(T, fr) and am.get("num") is not None:
            atoks = [k for k in mention_numbers(T, am["i"]) if k in nums and k not in used]
            if not atoks:
                atoks = [k for k, v in nums.items() if k[0] == fr["sent"] and v == Fraction(str(am["num"])) and k not in used][:1]
            used.update(atoks)
            ev.money = Fraction(str(th["num"])) * Fraction(str(am["num"]))
        elif am is not None and th is not None and am.get("num") is not None and qty is not None and thing != "$":
            atoks = [k for k in mention_numbers(T, am["i"]) if k in nums and k not in used]
            if not atoks:
                atoks = [k for k, v in nums.items() if k[0] == fr["sent"] and v == Fraction(str(am["num"])) and k not in used][:1]
            used.update(atoks)
            ev.money = Fraction(str(am["num"]))
        elif th is not None and th.get("num") is not None and thing_key(th) in price and base in ("buy", "purchase", "sell", "order"):
            ev.money = Fraction(str(th["num"])) * price[thing_key(th)]
        else:
            ev.money = None
        events.append(ev)
        for o in (ag, rc):
            if o and o not in owners:
                owners.append(o)
    if set(nums) - used:
        raise Refuse("unused numbers")
    # ---- link comparisons and fill elliptical things
    S = LinSys()
    for k, ev in enumerate(events):
        if ev.comp is None:
            continue
        kind, val, ref, _ = ev.comp
        prev = [e for e in events[:k] + events[k + 1:] if e.agent == ref and (ev.thing is None or e.thing == ev.thing or e.thing is None)]
        if not prev:
            raise Refuse("comparison reference")
        r = prev[-1] if any(e is not None for e in prev) else None
        if ev.thing is None:
            ev.thing = r.thing
        x = list(ev.term)[0]
        rt, rc_ = r.amount()
        if kind == "diff":       # x = ref + val
            co = {x: 1}
            for v, a in rt.items():
                co[v] = co.get(v, 0) - a
            S.eq(co, rc_ + val)
        else:                    # x = val * ref
            co = {x: 1}
            for v, a in rt.items():
                co[v] = co.get(v, 0) - val * a
            S.eq(co, val * rc_)
    for ev in events:
        if ev.thing is None:
            raise Refuse("thing")
    for pred, thing, term, const in groups:
        sel = [e for e in events if e.pred == pred and (thing is None or e.thing == thing)]
        if not sel:
            raise Refuse("group total without members")
        co = {}
        c0 = Fraction(0)
        for e in sel:
            for v, a in e.term.items():
                co[v] = co.get(v, 0) + a
            c0 += e.const
        if term:
            raise Refuse("unknown group total")
        S.eq(co, const - c0)
    # guards: a doer losing what they never had; 'each' prices not modelled
    had = set()
    for e in events:
        if e.kind in ("have", "gain"):
            had.add((e.agent, e.thing))
        if e.kind == "give":
            had.add((e.recip, e.thing))
        if e.kind in ("lose",) and (e.agent, e.thing) not in had and e.thing != "$":
            raise Refuse("loses what they never had")
    if re.search(r"\b(each|per|every|apiece)\b", text.lower()) and not any(e.money is not None for e in events):
        raise Refuse("each/per not modelled")
    # ---- stocks
    ver = {}

    def cur(o, t):
        ver.setdefault((o, t), 0)
        return "%s|%s|%d" % (o, t, ver[(o, t)])

    def step(o, t, sign, term, const, stock_of=None):
        old = cur(o, t)
        ver[(o, t)] += 1
        new = cur(o, t)
        co = {new: 1, old: -1}
        for v, a in term.items():
            if v == "@stock":
                v = stock_of or old
            co[v] = co.get(v, 0) - sign * a
        S.eq(co, sign * const)

    first = {}
    for ev in events:
        t, term, const = ev.thing, ev.term, ev.const
        if ev.kind == "have":
            key = (ev.agent, t)
            if key in ver:
                old = cur(*key); ver[key] += 1
            v = cur(*key)
            first.setdefault(key, v)
            co = {v: 1}
            for x, a in term.items():
                co[x] = co.get(x, 0) - a
            S.eq(co, const)
        elif ev.kind == "give":
            first.setdefault((ev.agent, t), cur(ev.agent, t)); first.setdefault((ev.recip, t), cur(ev.recip, t))
            gstock = cur(ev.agent, t)
            step(ev.agent, t, -1, term, const)
            step(ev.recip, t, +1, term, const, stock_of=gstock)
            if ev.money is not None and ev.pred in ("sell",):
                step(ev.agent, "$", +1, {}, ev.money); step(ev.recip, "$", -1, {}, ev.money)
        elif ev.kind == "lose":
            first.setdefault((ev.agent, t), cur(ev.agent, t))
            step(ev.agent, t, -1, term, const)
            if ev.money is not None and ev.pred == "sell":
                step(ev.agent, "$", +1, {}, ev.money)
        elif ev.kind == "gain":
            first.setdefault((ev.agent, t), cur(ev.agent, t))
            step(ev.agent, t, +1, term, const)
            if ev.money is not None and ev.pred in ("buy", "purchase", "order", "rent"):
                first.setdefault((ev.agent, "$"), cur(ev.agent, "$"))
                step(ev.agent, "$", -1, {}, ev.money)
        else:
            pass
    # ---- question
    return answer(qs, events, ver, first, S, owners, ants)


def answer(qs, events, ver, first, S, owners, ants):
    low = qs.lower().strip()
    m = re.match(r"^how (many|much)\s+(more\s+|less\s+|fewer\s+)?(.*)$", low)
    if not m:
        raise Refuse("question form")
    if m.group(2):
        raise Refuse("difference question")
    if re.match(r"^how much (is|are|was|were|does|did|do|will)\b", low) and not re.search(r"\b(have|has|had|left|spend|spent|pay|paid|earn|earned|make|made|save|saved)\b", low):
        raise Refuse("price question")
    rest = m.group(3)
    qp = [w for s in parse(qs, repair=True) for w in s]
    verbs = [w.lemma.lower() for w in qp if w.upos in ("VERB",) or (w.upos == "AUX" and w.lemma in ("have", "do"))]
    q_owners = []
    for w in qp:
        if w.upos == "PROPN" and w.form.lower() in owners:
            q_owners.append(w.form.lower())
        elif w.upos == "PRON" and w.form.lower() in ("he", "she", "they", "him", "her", "them"):
            q_owners.append("@pron")
        elif w.upos == "NOUN" and w.lemma.lower() in owners:
            q_owners.append(w.lemma.lower())
    toks = re.findall(r"[a-z$']+", rest)
    things_in_play = {e.thing for e in events}
    if m.group(1) == "much":
        thing = "$" if ("$" in things_in_play) else None
        if toks and toks[0] in ("money", "dollars", "cash"):
            thing = "$"
    else:
        thing = toks[0] if toks else None
        if thing and thing not in things_in_play:
            sing = thing[:-1] if thing.endswith("s") else thing
            cands = [t for t in things_in_play if t == sing or t.startswith(sing[:4]) or sing.startswith(t[:4])]
            if len(cands) == 1:
                thing = cands[0]
            elif len(things_in_play) == 1 and thing in ("did", "does", "do", "will", "can", "are", "were", "is", "was", "in", "of", "more", "items", "things"):
                thing = list(things_in_play)[0]
            else:
                raise Refuse("thing not in story")
    if thing is None:
        raise Refuse("thing")
    if re.search(r"\b(they|them|their)\b", low) and "@pron" in q_owners:
        q_owners = [o for o in q_owners if o != "@pron"] + [o for o in owners if o not in q_owners]
    prons = [o for o in q_owners if o == "@pron"]
    if prons:
        last = [e.agent for e in events if e.agent]
        cand = list(dict.fromkeys(reversed(last)))
        if not cand:
            raise Refuse("pronoun")
        q_owners = [cand[0] if o == "@pron" else o for o in q_owners]
    together = bool(re.search(r"\b(together|in total|altogether|combined|in all|total|both|all)\b", low))
    start = bool(re.search(r"\b(at first|initially|originally|in the beginning|to begin with|at the start|start with|started with|begin with|began with)\b", low))
    act = [v for v in verbs if v not in ("have", "do", "be", "leave", "remain", "need", "want", "will", "can")]
    # event question: "how many apples did Kim give/eat/buy (in total)?"
    if act and not re.search(r"\b(left|remain|now|have|has|had)\b", low):
        sel = [e for e in events if e.thing == thing and (e.pred in act or e.pred.split()[0] in act)
               and (not q_owners or e.agent in q_owners)]
        if not sel:
            raise Refuse("event question without event")
        others = [e for e in events if e.thing == thing and e not in sel and (not q_owners or e.agent in q_owners)]
        if others:
            raise Refuse("event question with other events on the same thing")
        tgt, c = {}, Fraction(0)
        for e in sel:
            for v, a in e.term.items():
                tgt[v] = tgt.get(v, 0) + a
            c += e.const
        if not tgt:
            return c
        S2 = LinSys(); S2.rows = list(S.rows)
        val = S2.value_of(tgt)
        return None if val is None else val + c
    # stock question
    named = [w.form.lower() for w in qp if w.upos == "PROPN"]
    if any(n not in owners for n in named):
        raise Refuse("question names an unknown owner")
    if re.search(r"\b(three|four|five|all) of them\b|\beach\b|\bevery\b", low):
        raise Refuse("group question")
    ows = q_owners or [o for o in owners if (o, thing) in ver]
    if len(ows) != 1 and not together:
        raise Refuse("owner")
    tgt = {}
    for o in ows:
        if (o, thing) not in ver:
            raise Refuse("owner without thing")
        v = first[(o, thing)] if start else "%s|%s|%d" % (o, thing, ver[(o, thing)])
        tgt[v] = tgt.get(v, 0) + 1
    return S.value_of(tgt)


def forced_value(text):
    try:
        v = solve(text)
    except Refuse:
        return None
    except (KeyError, IndexError, ValueError, ZeroDivisionError, TypeError, AttributeError):
        return None
    if v is None or v < 0:
        return None
    return v


def trace(text):
    """Debug view of what the formaliser read (for dev-train problems only)."""
    narrative, qs = split_question(text)
    trees = [Tree(s) for s in parse(narrative, repair=True) if s]
    for fr in frames_from_trees(trees):
        print(fr["pred"], fr["event"], {r: (f.get("head"), f.get("num")) for r, f in fr["roles"].items()}, fr["neg"])
    print("Q:", qs)
    try:
        print("->", solve(text))
    except Refuse as e:
        print("refuse", e)


# ---------------------------------------------------------------- rates x quantities (wages, speeds, prices)
CONV = {("minute", "hour"): Fraction(1, 60), ("hour", "minute"): Fraction(60), ("second", "minute"): Fraction(1, 60),
        ("minute", "second"): Fraction(60), ("hour", "second"): Fraction(3600), ("second", "hour"): Fraction(1, 3600),
        ("cent", "dollar"): Fraction(1, 100), ("dollar", "cent"): Fraction(100)}
ASK_MONEY = re.compile(r"\b(earn|earns|earned|make|makes|made|get|gets|got|paid|pay|pays|charge|charges|charged|spend|spends|spent|cost|costs|receive|receives|received|collect|collects|collected|save|saves|saved)\b")


def _qty_items(frames, trees):
    """(value, unit, per, agent, sent, i) for every number-bearing filler and clause quantity."""
    out, seen = [], set()
    for fr in frames:
        ag = owner_key(fr["roles"].get("agent"))
        T0 = next((T for T in trees if T.w[0].sent == fr["sent"]), None)
        for r, f in fr["roles"].items():
            if f and T0 is not None and f.get("sent") == fr["sent"] and f.get("i") and any(
                    c.form.lower() in ("every", "per", "each") for c in T0.children(f["i"])):
                continue     # "for every 6 minutes" is the rate's denominator
            if f and f.get("num") is not None and f.get("unit") and (f.get("sent"), f.get("i")) not in seen:
                seen.add((f.get("sent"), f.get("i")))
                out.append({"value": Fraction(str(f["num"])) / Fraction(str(f.get("per_value") or 1)), "unit": f["unit"],
                            "per": f.get("per"), "agent": ag, "sent": f.get("sent"), "i": f.get("i"), "role": r,
                            "pred": fr["pred"], "per_value": f.get("per_value")})
        T_ = next((T for T in trees if T.w[0].sent == fr["sent"]), None)
        for q in fr.get("quantities", []):
            k = (q["sent"], q["i"])
            w_ = T_[q["i"]] if T_ is not None else None
            if w_ is not None and w_.head and any(c.form.lower() in ("every", "per", "each", "a", "an") for c in T_.children(w_.head)):
                continue     # a rate's denominator ("every 6 minutes"), not a quantity
            if q.get("noun") and q["unit"]:
                if any(o["sent"] == q["sent"] and abs(o["value"] - Fraction(str(q["value"]))) == 0 and o["unit"] == q["unit"] for o in out):
                    continue
                out.append({"value": Fraction(str(q["value"])), "unit": q["unit"], "per": None, "agent": ag,
                            "sent": q["sent"], "i": q["i"], "role": q["role"], "pred": fr["pred"]})
    return out


def solve_rates(text):
    narrative, qs = split_question(text)
    low = qs.lower()
    trees = [Tree(s) for s in parse(narrative, repair=True) if s]
    if not trees:
        raise Refuse("empty")
    if re.search(r"%|\bpercent\b|\bhalf\b|\btwice\b|\btimes\b|\bmore than\b|\bless than\b|\bfewer\b|\bleft\b|\bremain|\bchange\b|\bprofit\b|\bdiscount\b|\btax\b|\baverage\b|\beach\b|\d/\d|\brest\b|\bback\b|\bagain\b|\btwo-way\b|\bround trip", text.lower()):
        raise Refuse("not a pure rate problem")
    if re.search(r"\d", qs) or re.search(r"\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|hundred)\b", qs.lower()):
        raise Refuse("numbers in the question")
    frames = frames_from_trees(trees)
    nums = numbers_in(trees)
    items = _qty_items(frames, trees)
    rates = [q for q in items if q["per"]]
    if len(rates) != 1:
        raise Refuse("rates")
    R = rates[0]
    m = re.match(r"^how (many|much)\s+(\w+)?", low)
    if not m:
        raise Refuse("question form")
    if m.group(1) == "much":
        if not (ASK_MONEY.search(low) or "money" in low or "$" in text):
            raise Refuse("question unit")
        target = "dollar"
    else:
        target = (m.group(2) or "").rstrip("s")
    if not (R["unit"] == target or (R["unit"] + "s").startswith(target) or target.startswith(R["unit"])):
        raise Refuse("rate unit is not the asked unit")
    used = {(R["sent"], R["i"])}
    total = R["value"]
    per = R["per"]
    for _ in range(3):
        cands = [q for q in items if (q["sent"], q["i"]) not in used and (q["unit"] == per or (q["unit"], per) in CONV)]
        if not cands:
            raise Refuse("no quantity for the rate's unit")
        agents = {q["agent"] for q in cands} | {R["agent"]}
        agents.discard(None)
        if len(agents) > 1:
            raise Refuse("several agents")
        pers = {q["per"] for q in cands}
        if len(pers) > 1:
            raise Refuse("mixed quantities")
        s = Fraction(0)
        for q in cands:
            s += q["value"] * (CONV.get((q["unit"], per), Fraction(1)) if q["unit"] != per else 1)
            used.add((q["sent"], q["i"]))
        total *= s
        per = pers.pop()
        if not per:
            break
    if per:
        raise Refuse("rate chain open")
    # every number in the problem is used: the used nouns and their own number words only
    used_tok = set()
    for T in trees:
        for (snt, i) in used:
            if T.w[0].sent == snt and i:
                used_tok.add((snt, i))
                for c in T.children(i):
                    if c.deprel in ("nummod", "nummod:gov", "compound") or c.upos == "NUM":
                        used_tok.add((snt, c.i))
                        for g in T.children(c.i):
                            if g.upos == "NUM":
                                used_tok.add((snt, g.i))
                if T[i].upos == "NUM" and T[i].head:
                    used_tok.add((snt, T[i].head))
    # per-value numbers ("every 30 seconds") are used by the rate
    for T in trees:
        for w in T.w:
            if w.upos == "NUM" and w.head and T[w.head].lemma.lower() in (R["per"],) and any(
                    c.form.lower() in ("every", "per", "each") for c in T.children(w.head)):
                used_tok.add((w.sent, w.i))
    # a repeated activity with no number of its own ("then walked back") would change the total
    preds_used = {q["pred"] for q in items if (q["sent"], q["i"]) in used}
    for fr in frames:
        if fr["pred"] in preds_used and not any(f and f.get("num") is not None for f in fr["roles"].values()) and \
                not any((q["sent"], q["i"]) in used for q in fr.get("quantities", [])):
            raise Refuse("repeated activity without a number")
    for k in nums:
        if k not in used_tok:
            # a number token attached to a used noun as nummod is fine; anything else is not
            raise Refuse("unused numbers")
    return total


_solve_plain = solve


def solve(text):
    try:
        return solve_rates(text)
    except Refuse:
        return _solve_plain(text)
