"""Passage-level state: who has what, when.

    from nnstruct import passage_state
    st = passage_state("Maya had 12 marbles. She gave 5 to her brother. How many marbles does Maya have now?")
    st["entities"]  # [{"id": "e1", "name": "Maya", "kind": "person", "mentions": [[0, 1, "Maya"], [1, 1, "She"]]}, ...]
    st["events"]    # [{"sent": 0, "type": "has", "agent": "e1", "thing": "e3", "amount": 12, ...}, {"sent": 1, "type": "gives", ...}]
    st["states"]    # [{"after_sent": 0, "owner": "e1", "thing": "e3", "quantity": 12}, {"after_sent": 1, ...: 7}, ...]
    st["question"]  # {"asks": "quantity", "owner": "e1", "thing": "e3", "after_sent": 1, "answer": 7, "frame": {...}}

Entities: people and groups (names, pronouns and definite descriptions linked by coreference),
places, and one entity per kind of counted thing (apple, marble, dollar). Events come from the
frames of each sentence, in order: has (a stated stock), gives (agent -> recipient), gains, loses,
moves (an object to a person or place; non-numeric). Amounts may be numbers, a proportion of the
current stock ("half of them", "20% of her money"), "the rest" (all that is left), or per member
("each of her 3 friends got 2"). States are replayed from the events with exact fractions; a stock
never stated is unknown (None), except that a recipient with no earlier state starts from 0.
The question is read with the same frames and points at one owner, thing and time.
"""
import re
from fractions import Fraction

from .pipeline import parse
from .roles import Tree, frames_from_trees, main_frame, coref, MONEY_WORDS
from .quantity import relations_in, number, FRAC_WORDS

HAVE = {"have", "own", "possess", "hold", "keep", "contain", "carry", "store", "be", "start", "begin", "collect"}
GAIN = {"buy", "get", "receive", "find", "earn", "make", "bake", "pick", "collect", "win", "catch", "gather", "grow",
        "harvest", "save", "borrow", "obtain", "acquire", "purchase", "produce", "build", "create", "knit", "draw",
        "write", "add", "take", "gain", "score", "cook", "prepare", "plant", "raise", "rent", "adopt", "inherit",
        "accept", "steal", "grab", "fetch", "bring", "order", "download", "pick up", "sew", "paint", "fold", "brew",
        "lay", "hatch", "grow", "receive", "bake up", "mine", "fish", "hunt", "bag", "score"}
LOSE = {"lose", "eat", "spend", "use", "drink", "break", "drop", "waste", "consume", "spill", "sell", "give away",
        "donate", "throw away", "use up", "pay", "burn", "destroy", "discard", "remove", "release", "crack", "pop",
        "return", "misplace", "devour", "tear", "ruin", "shed", "hand out", "give out", "pass out", "throw", "toss",
        "sell off", "eat up", "finish", "bite", "munch", "drink up", "lend"}
GIVE = {"give", "hand", "pass", "send", "lend", "loan", "pay", "donate", "sell", "deliver", "mail", "offer", "share",
        "award", "present", "tip", "feed", "return", "trade", "ship", "throw", "toss", "refund", "transfer",
        "give out", "hand out", "pass out", "hand over", "give back", "bring", "take"}
MOVE = {"put", "place", "move", "carry", "take", "bring", "leave", "drop", "set", "hide", "store", "hang", "throw",
        "toss", "send", "pack", "stash", "slip", "lay", "shove", "kick", "roll", "return"}
PERSON_KINDS = ("PERSON", "NAME", "ORG")


def _low(x):
    return (x or "").lower()


class Entities:
    """Entity table built from mentions, coreference chains and counted-thing lemmas."""

    def __init__(self, chains=None):
        self.list = []
        self.by_key = {}      # (sent, i) -> entity id
        self.by_name = {}     # lowercase name/lemma -> entity id
        self.chains = chains or {}        # (sent, i) -> coreference chain number
        self.by_chain = {}
        self.last_thing = None

    def _new(self, name, kind):
        eid = "e%d" % (len(self.list) + 1)
        self.list.append({"id": eid, "name": name, "kind": kind, "mentions": []})
        self.by_name.setdefault(_low(name), eid)
        return eid

    def get(self, eid):
        return next(e for e in self.list if e["id"] == eid)

    def of_filler(self, f, kind_hint=None):
        """Entity id for a frame filler (creating it on first sight)."""
        if not f:
            return None
        key = (f.get("sent"), f.get("i"))
        if key in self.by_key:
            return self.by_key[key]
        ch = self.chains.get(key)
        if ch is not None and ch in self.by_chain:
            eid = self.by_chain[ch]
            self.by_key[key] = eid
            self.get(eid)["mentions"].append([f.get("sent"), f.get("i"), f.get("text") or f.get("head")])
            return eid
        head = f.get("head") or ""
        t = f.get("type")
        hl = _low(head)
        # elliptical or anaphoric things: "gave 5", "found 3 more", "the rest", "them", "it"
        if kind_hint in ("thing", None) and (f.get("upos") == "NUM" or hl in ("rest", "remainder", "more", "some", "them",
                                                                                "it", "others", "remaining", "ones", "one", "lot")) \
                and self.last_thing is not None and f.get("upos") != "PROPN" and kind_hint != "person":
            eid = self.last_thing
            if ch is not None:
                self.by_chain[ch] = eid
            self.by_key[key] = eid
            return eid
        if kind_hint == "person" and (f.get("upos") == "PROPN" or t in PERSON_KINDS or f.get("pron")):
            kind = "group" if t == "ORG" or hl in ("they", "them") else "person"
            name = head
        elif f.get("upos") == "PROPN" or t in PERSON_KINDS and head[:1].isupper():
            kind = "person" if t in ("PERSON", "NAME") else ("group" if t == "ORG" else "place" if t == "PLACE" else "person")
            name = head
        elif t == "PLACE" or kind_hint == "place":
            kind, name = "place", _low(head)
        elif t == "PERSON":
            kind, name = ("group" if head.endswith("s") else "person"), _low(head)
        else:
            kind, name = kind_hint or "thing", _low(head)
        if name in ("$", "dollar", "money", "cash") or name in MONEY_WORDS:
            name = "dollar"
        eid = self.by_name.get(_low(name)) if kind in ("thing", "place") or f.get("upos") == "PROPN" else None
        if eid is None and kind == "person" and _low(name) in self.by_name and f.get("upos") == "PROPN":
            eid = self.by_name[_low(name)]
        if eid is None:
            eid = self._new(name, kind)
        if f.get("sent") is not None and f.get("i"):
            self.by_key[key] = eid
            self.get(eid)["mentions"].append([f.get("sent"), f.get("i"), f.get("text") or head])
            if ch is not None:
                self.by_chain.setdefault(ch, eid)
        if self.get(eid)["kind"] == "thing" and _low(self.get(eid)["name"]) != "dollar":
            self.last_thing = eid
        return eid


def _amount(f, T, rels, cur_stock):
    """Amount term for a theme/amount filler: (value or None, kind) with kind number / proportion / rest / unknown."""
    if f is None:
        return None, "unknown"
    if f.get("num") is not None:
        return Fraction(str(f["num"])), "number"
    if f.get("proportion") is not None:
        return Fraction(str(f["proportion"])).limit_denominator(1000), "proportion"
    txt = _low(f.get("text"))
    if re.search(r"\b(rest|remaining|remainder|leftover|left over|all of them|all of it|everything|all)\b", txt):
        return None, "rest"
    return None, "unknown"


def passage_state(text):
    """Entities, events, states and the question pointer for a multi-sentence passage (see module doc)."""
    text = re.sub(r"\s+", " ", text.strip())
    sents = re.split(r"(?<=[.!?])\s+", text)
    qs = [s for s in sents if s.endswith("?")]
    question = qs[-1] if qs else None
    narrative = " ".join(s for s in sents if s is not question)
    trees = [Tree(s) for s in parse(narrative, repair=True) if s]
    frames = frames_from_trees(trees)
    # pronoun and description chains from the coreference model: link every mention of a chain to one entity
    try:
        from . import corefmodel
        chains = corefmodel.chains(trees)
    except Exception:
        chains = None
    E = Entities(chains)
    ants = coref(trees)
    tree_of = {T.w[0].sent: T for T in trees}
    events = []
    for fr in frames:
        T = tree_of[fr["sent"]]
        ro = fr["roles"]
        base = fr["pred"].split()[0]
        if fr["neg"] or fr.get("kind") == "predication" and fr["event"] not in ("exist",):
            continue
        ag = E.of_filler(ro.get("agent"), "person")
        rc = E.of_filler(ro.get("recipient"), "person")
        th = ro.get("theme")
        am = ro.get("amount")
        goal = ro.get("goal") or (ro.get("location") if base in MOVE else None)
        qty_f = th if (th and (th.get("num") is not None or th.get("proportion") is not None or
                               re.search(r"\b(rest|remaining|all)\b", _low(th.get("text"))))) else None
        if qty_f is None and am is not None and am.get("kind") == "money":
            qty_f = am
        thing = None
        if qty_f is am and am is not None:
            thing = E.of_filler({"head": "dollar", "sent": None, "i": None})
        elif th is not None:
            thing = E.of_filler(th)
        if thing is None:
            continue
        val, vkind = _amount(qty_f, T, None, None)
        ev = {"sent": fr["sent"], "pred": fr["pred"], "agent": ag, "recipient": rc, "thing": thing, "amount": val,
              "amount_kind": vkind if qty_f is not None else ("item" if th is not None else "unknown"), "type": None}
        if fr["event"] == "exist":
            loc = ro.get("location")
            ev["type"] = "has"; ev["agent"] = E.of_filler(loc, "place") if loc else None
        elif base in HAVE and not rc:
            ev["type"] = "has"
        elif ag and rc and ag != rc and (base in GIVE or fr["event"] in ("transfer", "communicate")):
            ev["type"] = "gives"
        elif goal is not None and base in MOVE and qty_f is None:
            ev["type"] = "moves"; ev["recipient"] = E.of_filler(goal, "place")
        elif base in LOSE or fr["pred"] in LOSE:
            ev["type"] = "loses"
        elif base in GAIN or fr["pred"] in GAIN:
            ev["type"] = "gains"
        elif rc and base in GIVE:
            ev["type"] = "gives"
        else:
            continue
        # "each of her 3 friends got 2": per-member amounts
        if rc and (ro.get("recipient") or {}).get("num") and re.search(r"\beach\b", " ".join(w.form.lower() for w in T.w)):
            ev["per_member"] = int(ro["recipient"]["num"])
        events.append(ev)
    # ---- replay
    states = []
    stock = {}

    def cur(o, t):
        return stock.get((o, t))

    def setq(o, t, q, when):
        stock[(o, t)] = q
        states.append({"after_sent": when, "owner": o, "thing": t, "quantity": _num(q)})

    for ev in events:
        o, r, t, a, k = ev["agent"], ev["recipient"], ev["thing"], ev["amount"], ev["amount_kind"]
        s = ev["sent"]
        if ev["type"] == "has":
            if o is not None:
                setq(o, t, a if k == "number" else None, s)
            continue
        if ev["type"] == "moves":
            holders = [key for key, q in stock.items() if key[1] == t and q]
            for key in holders:
                setq(key[0], t, Fraction(0), s)
            if r is not None:
                setq(r, t, Fraction(1), s)
            continue
        base_owner = o
        have = cur(base_owner, t) if base_owner else None
        if k == "proportion":
            amt = a * have if (a is not None and have is not None) else None
        elif k == "rest":
            amt = have
        elif k == "number":
            amt = a * ev.get("per_member", 1)
        else:
            amt = None
        ev["amount_value"] = _num(amt)
        if ev["type"] == "gives":
            if o is not None:
                setq(o, t, (have - amt) if (have is not None and amt is not None) else None, s)
            if r is not None:
                rh = cur(r, t)
                rh = Fraction(0) if rh is None and (r, t) not in stock else rh
                setq(r, t, (rh + amt) if (rh is not None and amt is not None) else None, s)
        elif ev["type"] == "gains" and o is not None:
            if have is None and (o, t) not in stock:
                have = Fraction(0)          # a stock first met by gaining starts from nothing
            setq(o, t, (have + amt) if (have is not None and amt is not None) else None, s)
        elif ev["type"] == "loses" and o is not None:
            setq(o, t, (have - amt) if (have is not None and amt is not None) else None, s)
    for ev in events:
        ev["amount"] = _num(ev["amount"])
    q = _question(question, E, events, states, len(trees)) if question else None
    return {"entities": E.list, "events": events, "states": states, "question": q, "sentences": len(trees)}


def _num(q):
    if q is None:
        return None
    q = Fraction(q)
    return int(q) if q.denominator == 1 else float(q)


def _state_at(states, owner, thing, when):
    val = None
    found = False
    for st in states:
        if st["owner"] == owner and st["thing"] == thing and st["after_sent"] <= when:
            val, found = st["quantity"], True
    return val if found else None


def _question(qtext, E, events, states, nsent):
    from . import frames as _frames
    f = _frames(qtext, main_only=True)
    low = qtext.lower()
    out = {"text": qtext, "asks": None, "owner": None, "thing": None, "after_sent": nsent - 1, "answer": None}
    if f is None:
        return out
    out["frame"] = {"pred": f["pred"], "roles": {r: x.get("head") for r, x in f["roles"].items()}}
    if re.search(r"\b(at first|initially|originally|in the beginning|to begin with|at the start|before)\b", low):
        out["after_sent"] = -1
    asks = f.get("asks") or {}
    ro = f["roles"]

    def ent_of(x, kinds=None):
        if not x:
            return None
        h = _low(x.get("head"))
        if x.get("pron"):
            h = _low(x.get("head"))
        cands = [e for e in E.list if _low(e["name"]) == h or (h.endswith("s") and _low(e["name"]) == h[:-1])]
        if kinds:
            cands = [e for e in cands if e["kind"] in kinds] or cands
        return cands[0]["id"] if cands else None

    wh_role = asks.get("role")
    th = ro.get("theme") or ro.get("amount")
    if wh_role in ("location", "goal") or low.startswith("where"):
        out["asks"] = "location"
        out["thing"] = ent_of(ro.get("theme")) or ent_of(ro.get("agent"))
        holders = [st for st in states if st["thing"] == out["thing"] and st["after_sent"] <= out["after_sent"]]
        last = {}
        for st in holders:
            last[st["owner"]] = st["quantity"]
        have = [o for o, q in last.items() if q]
        out["answer"] = have[-1] if have else None
        return out
    if low.startswith("who") or wh_role == "agent" and asks.get("type") == "PERSON":
        out["asks"] = "owner"
        out["thing"] = ent_of(th)
        last = {}
        for st in states:
            if st["thing"] == out["thing"] and st["after_sent"] <= out["after_sent"]:
                last[st["owner"]] = st["quantity"]
        have = [o for o, q in last.items() if q and E.get(o)["kind"] in ("person", "group")]
        out["answer"] = have[-1] if have else None
        return out
    # quantity or event amount
    thing = ent_of(th) if th is not None else None
    if thing is None and asks.get("unit"):
        thing = ent_of({"head": asks["unit"]})
    if thing is None and ("money" in low or "$" in low or "dollars" in low or "how much" in low):
        thing = E.by_name.get("dollar")
    owner = None
    for r in ("agent", "recipient"):
        if r in ro and not ro[r].get("wh"):
            owner = ent_of(ro[r], ("person", "group", "place"))
            if owner:
                break
    if owner is None:
        for e in E.list:
            if e["kind"] in ("person", "group") and re.search(r"\b%s\b" % re.escape(_low(e["name"])), low):
                owner = e["id"]
                break
    if owner is None:
        people = [e for e in E.list if e["kind"] in ("person", "group")]
        if len(people) == 1:
            owner = people[0]["id"]
    out["owner"], out["thing"] = owner, thing
    verb = f["pred"].split()[0]
    if verb not in HAVE and verb not in ("do", "leave", "remain") and not re.search(r"\b(left|now|have|has|had|remain)\b", low):
        out["asks"] = "amount"
        evs = [e for e in events if e["thing"] == thing and (e["agent"] == owner or e["recipient"] == owner)
               and (e["pred"] == f["pred"] or e["pred"].split()[0] == verb)]
        if evs:
            out["after_sent"] = evs[-1]["sent"]
            out["answer"] = sum(e.get("amount_value") or 0 for e in evs) if all(e.get("amount_value") is not None for e in evs) else None
        return out
    out["asks"] = "quantity"
    out["answer"] = _state_at(states, owner, thing, out["after_sent"]) if owner and thing else None
    return out
