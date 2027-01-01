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
LOSE = {"chew", "nibble", "sip", "swallow", "gobble", "snack", "lick", "use", "lose", "eat", "spend", "use", "drink", "break", "drop", "waste", "consume", "spill", "sell", "give away",
        "donate", "throw away", "use up", "pay", "burn", "destroy", "discard", "remove", "release", "crack", "pop",
        "return", "misplace", "devour", "tear", "ruin", "shed", "hand out", "give out", "pass out", "throw", "toss",
        "sell off", "eat up", "finish", "bite", "munch", "drink up", "lend"}
GIVE = {"share", "divide", "split", "distribute", "give", "hand", "pass", "send", "lend", "loan", "pay", "donate", "sell", "deliver", "mail", "offer", "share",
        "award", "present", "tip", "feed", "return", "trade", "ship", "throw", "toss", "refund", "transfer",
        "give out", "hand out", "pass out", "hand over", "give back", "bring", "take"}
MOVE = {"put", "place", "move", "carry", "take", "bring", "leave", "drop", "set", "hide", "store", "hang", "throw",
        "toss", "send", "pack", "stash", "slip", "lay", "shove", "kick", "roll", "return"}
PERSON_KINDS = ("PERSON", "NAME", "ORG")
NOT_KIND = {"more", "many", "few", "other", "remaining", "extra", "several", "same", "different", "new", "total", "whole",
            "last", "first", "next", "left", "own", "additional", "only", "fewer", "much", "such", "equal", "entire"}
# VerbNet class prefixes, as a fallback for verbs not in the lists above
VN_KIND = [("give-13.1", "give"), ("contribute-13.2", "give"), ("future_having-13.3", "give"), ("exchange-13.6", "give"),
           ("fulfilling-13.4.1", "give"), ("equip-13.4.2", "give"),
           ("get-13.5.1", "gain"), ("obtain-13.5.2", "gain"), ("build-26.1", "gain"), ("create-26.4", "gain"),
           ("preparing-26.3", "gain"), ("cooking-45.3", "gain"), ("grow-26.2", "gain"), ("performance-26.7", "gain"),
           ("berry-13.7", "gain"), ("steal-10.5", "gain"), ("hunt-35.1", "gain"), ("knead-26.5", "gain"),
           ("eat-39.1", "lose"), ("gobble-39.3", "lose"), ("devour-39.4", "lose"), ("dine-39.5", "lose"),
           ("consume-66", "lose"), ("break-45.1", "lose"), ("destroy-44", "lose"), ("pay-68", "lose"),
           ("put-9.1", "move"), ("put_spatial-9.2", "move"), ("funnel-9.3", "move"), ("put_direction-9.4", "move"),
           ("pour-9.5", "move"), ("coil-9.6", "move"), ("spray-9.7", "move"), ("fill-9.8", "move"), ("pocket-9.10", "move"),
           ("concealment-16", "move"), ("remove-10.1", "move"), ("carry-11.4", "move"), ("bring-11.3", "move"),
           ("slide-11.2", "move"), ("send-11.1", "move"), ("throw-17.1", "move"), ("push-12", "move"),
           ("transfer_mesg", None)]


def vn_kind(lemma):
    try:
        from .verbnet import classes_of
        cs = classes_of(lemma)[:3]
    except Exception:
        return None
    for c in cs:
        for pre, k in VN_KIND:
            if c[0].startswith(pre):
                return k
    return None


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
        self.tree_of = {}

    def _new(self, name, kind):
        eid = "e%d" % (len(self.list) + 1)
        self.list.append({"id": eid, "name": name, "kind": kind, "mentions": []})
        self.by_name.setdefault(_low(name), eid)
        return eid

    def modifier(self, f):
        """A colour, size or material adjective, or a compound noun, that names a kind: "red" in "3 red pens"."""
        T = self.tree_of.get(f.get("sent")) if f.get("sent") is not None else None
        if T is None or not f.get("i") or f["i"] > len(T.w):
            return None
        for c in T.children(f["i"]):
            if c.deprel == "amod" and c.lemma.lower() not in NOT_KIND and c.upos == "ADJ":
                return c.lemma.lower()
            if c.deprel == "compound" and c.upos == "NOUN":
                return c.lemma.lower()
        return None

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
        if kind_hint in ("thing", None) and f.get("num") is not None and hl in ("her", "him") and self.last_thing is not None:
            self.by_key[key] = self.last_thing
            return self.last_thing
        if kind_hint in ("thing", None) and (f.get("upos") == "NUM" or hl in ("rest", "remainder", "more", "some", "them", "they", "hers", "his", "theirs", "mine", "ours", "yours",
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
            kind, name = ("thing" if kind_hint in (None, "person") else kind_hint), _low(head)
        if name in ("$", "dollar", "money", "cash") or name in MONEY_WORDS:
            name = "dollar"
        mod = self.modifier(f)
        if kind == "thing" and mod:
            name = mod + " " + name
        elif kind == "thing" and name not in self.by_name:
            variants = [e["id"] for e in self.list if e["kind"] == "thing" and _low(e["name"]).endswith(" " + name)]
            if len(variants) == 1:
                eid = variants[0]
                if f.get("sent") is not None and f.get("i"):
                    self.by_key[key] = eid
                return eid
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
        chains = corefmodel.chains(trees, passage=True)
    except Exception:
        chains = None
    E = Entities(chains)
    ants = coref(trees)
    tree_of = {T.w[0].sent: T for T in trees}
    E.tree_of = tree_of
    events = []
    rels_by_sent = {}
    ctx = {}
    for T in trees:
        try:
            for r_ in relations_in(T, ants, ctx):
                if r_.get("type") in ("more", "times") and r_.get("subject") and r_.get("than"):
                    rels_by_sent.setdefault(T.w[0].sent, []).append(r_)
        except Exception:
            pass
    last_amount = {}
    for fr in frames:
        T = tree_of[fr["sent"]]
        ro = fr["roles"]
        base = fr["pred"].split()[0]
        if fr["neg"] or fr.get("kind") == "predication" and fr["event"] not in ("exist",):
            continue
        ins = ro.get("instrument")
        if fr.get("via") == "use" and ins is not None and ins.get("num") is not None:
            events.append({"sent": fr["sent"], "pred": "use", "agent": E.of_filler(ro.get("agent"), "person"), "recipient": None,
                           "thing": E.of_filler(ins), "amount": Fraction(str(ins["num"])), "amount_kind": "number",
                           "type": "loses", "text": " ".join(w.form.lower() for w in T.w)})
        ag = E.of_filler(ro.get("agent"), "person")
        if base in ("share", "divide", "split", "distribute") and "recipient" not in ro and ro.get("beneficiary"):
            ro = dict(ro); ro["recipient"] = ro.pop("beneficiary")       # "shared them among her 4 friends"
        rc = E.of_filler(ro.get("recipient"), "person")
        th = ro.get("theme")
        am = ro.get("amount")
        goal = ro.get("goal") or (ro.get("location") if base in MOVE else None)
        qty_f = th if (th and (th.get("num") is not None or th.get("proportion") is not None or
                               re.search(r"\b(rest|remaining|all)\b", _low(th.get("text"))))) else None
        if qty_f is None and am is not None and (am.get("kind") == "money" or am.get("proportion") is not None):
            qty_f = am
        thing = None
        if qty_f is am and am is not None and am.get("kind") == "money":
            thing = E.of_filler({"head": "dollar", "sent": None, "i": None})
        elif qty_f is am and am is not None:
            thing = E.of_filler(am)
        elif th is not None:
            thing = E.of_filler(th)
        af = ro.get("agent")
        if thing is None and th is None and af is not None and af.get("num") is not None and \
                base in ("go", "leave", "walk", "run", "fly", "swim", "depart", "drive", "ride", "escape", "exit", "move", "hop",
                         "get", "come", "return") and E.last_thing is not None:
            # "45 of them went on a trip": part of a counted set leaves whoever holds it
            t_ = E.last_thing
            gl = ro.get("goal") or ro.get("location")
            dest = E.of_filler(gl, "place") if gl is not None and base != "leave" and _low(gl.get("head")) not in ("trip", "walk", "holiday", "vacation") else None
            events.append({"sent": fr["sent"], "pred": fr["pred"], "agent": None, "recipient": dest, "thing": t_,
                           "amount": Fraction(str(af["num"])), "amount_kind": "number", "type": "gives" if dest else "loses",
                           "text": " ".join(w.form.lower() for w in T.w)})
            continue
        if thing is None:
            rl = [r_ for r_ in fr.get("relations") or [] if r_.get("type") in ("more", "times") and r_.get("thing")]
            if not rl:
                continue
            thing = E.of_filler({"head": rl[0]["thing"], "sent": None, "i": None})
        if _low(E.get(thing)["name"]) != "dollar":
            E.last_thing = thing
        val, vkind = _amount(qty_f, T, None, None)
        akind = vkind if qty_f is not None else ("item" if th is not None else "unknown")
        factor_used = None
        ell = re.match(r"^(twice|half|(\w+) times) as (many|much)\b", _low((th or {}).get("text")))
        if ell and E.last_thing is not None:
            fac = {"twice": Fraction(2), "half": Fraction(1, 2)}.get(ell.group(1))
            if fac is None:
                from .quantity import NUMWORD
                w_ = ell.group(2)
                n_ = NUMWORD.get(w_) if not w_.isdigit() else int(w_)
                fac = Fraction(n_) if n_ is not None else None
            prev = last_amount.get(fr["sent"]) or (last_amount[max(last_amount)] if last_amount else None)
            if fac is not None and prev is not None:
                thing, val, akind = prev[0], prev[1] * fac, "number"
                factor_used = fac
        if th is not None and th.get("num") is None and th.get("proportion") is None and (_low(th.get("head")) in ("they", "it") or _low(th.get("text")) in ("them", "it", "all of them", "all of it")) and base in ("share", "divide", "split", "distribute",
                                                                                 "give", "sell", "eat", "lose", "donate"):
            akind = "rest"           # "shared them among", "gave it away": all of it
        if qty_f is None and th is not None and th.get("sent") == fr["sent"] and th.get("i") and th["i"] <= len(T.w):
            tw = T[th["i"]]
            dets = {c.form.lower() for c in T.children(tw.i) if c.deprel in ("det", "nmod:poss", "det:poss")}
            if tw.xpos in ("NN", "NNP") and (dets & {"a", "an", "one", "the", "this", "that", "his", "her", "their", "my", "its",
                                                      "our", "your"} or any(c.deprel == "nmod:poss" for c in T.children(tw.i))):
                val, akind = Fraction(1), "number"      # a single item: "the key", "a red ball", "her book"
            elif tw.upos == "PRON" and tw.form.lower() in ("it", "him", "her"):
                val, akind = Fraction(1), "number"
        ev = {"conf": fr.get("confidence"), "sent": fr["sent"], "pred": fr["pred"], "agent": ag, "recipient": rc, "thing": thing, "amount": val,
              "text": " ".join(w.form.lower() for w in T.w), "amount_kind": akind, "type": None, "factor": factor_used}
        if fr["event"] == "exist":
            loc = ro.get("location")
            ev["type"] = "has"; ev["agent"] = E.of_filler(loc, "place") if loc else None
        elif goal is not None and base in MOVE and qty_f is None:
            ev["type"] = "moves"; ev["recipient"] = E.of_filler(goal, "place")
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
            vk = vn_kind(base)
            if vk == "give" and rc:
                ev["type"] = "gives"
            elif vk == "give" or vk == "lose":
                ev["type"] = "loses"
            elif vk == "gain":
                ev["type"] = "gains"
            elif vk == "move" and goal is not None:
                ev["type"] = "moves"; ev["recipient"] = E.of_filler(goal, "place")
            elif vk == "move" and rc:
                ev["type"] = "gives"
            else:
                continue
        # "got 3 apples from Jo", "bought a kite from the shop": the source gives to the doer
        src = ro.get("source")
        if ev["type"] in ("gains", "moves") and src is not None and ag is not None and (
                src.get("type") in PERSON_KINDS or src.get("upos") == "PROPN" or src.get("pron")):
            ev["type"], ev["agent"], ev["recipient"] = "gives", E.of_filler(src, "person"), ag
        # handing something over with the receiver parsed as a goal: "passed the salt over to Ben"
        if ev["type"] == "loses" and goal is not None and (base in GIVE or vn_kind(base) == "give") and (
                goal.get("type") in PERSON_KINDS or goal.get("upos") == "PROPN" or goal.get("pron")):
            ev["type"], ev["recipient"] = "gives", E.of_filler(goal, "person")
        # "Nora gave 1 book back": back to whoever last gave to her
        if ev["type"] in ("loses", "gives") and ev["recipient"] is None and re.search(r"\bback\b", ev["text"]):
            prev = [e for e in events if e["type"] == "gives" and e["recipient"] == ag and e["agent"] is not None]
            if prev:
                ev["type"], ev["recipient"] = "gives", prev[-1]["agent"]
        # "4 pencils to each of her 2 cousins": the recipient is the group; amounts are per member
        rf = ro.get("recipient")
        if rf and _low(rf.get("head")) in ("each", "every", "all", "both") and rf.get("sent") == fr["sent"] and rf.get("i"):
            of = [c for c in T.children(rf["i"]) if c.deprel.startswith("nmod")]
            if of:
                from .roles import mention
                gm = mention(T, of[0].i, ants)
                ev["recipient"] = E.of_filler(gm, "person")
                size = gm.get("num") or (2 if _low(rf.get("head")) == "both" else None)
                if size:
                    ev["per_member"] = int(size)
                else:
                    ev["amount_kind"] = "unknown"
        elif rf and rf.get("num") and re.search(r"\beach\b", ev["text"]):
            ev["per_member"] = int(rf["num"])
        # "Kim has 5 more apples than Jo", "twice as many as Jo": the amount is relative to another stock
        if ev["type"] in ("has", "gains") and ag is not None:
            me = _low(E.get(ag)["name"])
            for r_ in rels_by_sent.get(fr["sent"], []):
                subj, than = _low(r_["subject"]), _low(r_["than"])
                if me in (subj, than) and subj != than:
                    other = than if me == subj else subj
                    ev["relative"] = {"type": r_["type"], "value": Fraction(r_["value"]), "other": other,
                                      "inverse": me != subj}
                    break
        # buying with money: the money is spent ("bought a game for 35 dollars")
        if ev["type"] == "gains" and _low(E.get(thing)["name"]) == "dollar" and base in ("buy", "purchase", "order", "rent", "get", "pay"):
            ev["type"] = "loses"
        # "shared them equally among her 4 friends": the group receives, each member a share
        bf = ro.get("recipient")
        if base in ("share", "divide", "split", "distribute") and bf is not None and bf.get("num"):
            ev["share_among"] = int(bf["num"])
            ev.pop("per_member", None)
        # "each had 10 cards": every member holds the amount
        if re.search(r"\beach\b", ev["text"]) and ev["type"] == "has":
            ev["each_member"] = True
        # "He already had 9 stamps": a stock from before the story's changes
        if ev["type"] == "has" and re.search(r"\b(already|also)\b", ev["text"]):
            ev["already"] = True
        # "45 of them went on a trip": part of a held set leaves
        if ev["type"] is None:
            pass
        if ev.get("amount") is not None and ev["amount_kind"] == "number":
            last_amount[fr["sent"]] = (thing, Fraction(ev["amount"]))
        events.append(ev)
        # "Priya and her brother Karan had 30 stickers altogether": a group agent with members
        af = ro.get("agent")
        if af and af.get("sent") == fr["sent"] and af.get("i"):
            from .roles import mention
            cj = [c for c in T.children(af["i"]) if c.deprel == "conj" and c.upos in ("PROPN", "NOUN", "PRON")]
            if cj:
                ev["members"] = [ag] + [E.of_filler(mention(T, c.i, ants), "person") for c in cj]
        # "spent $12 on a hat and $8 on socks": conjoined amounts are events of their own
        if qty_f is not None and qty_f.get("sent") == fr["sent"] and qty_f.get("i"):
            from .roles import mention
            sib = [c for c in T.children(fr["i"]) if c.deprel == "conj" and c.upos in ("SYM", "NUM") and
                   not any(g.deprel in ("nsubj", "obj") for g in T.children(c.i))] if fr["i"] <= len(T.w) else []
            for c in list(T.children(qty_f["i"])) + sib:
                if c.deprel == "conj":
                    cm = mention(T, c.i, ants)
                    if cm.get("num") is not None:
                        e2 = dict(ev); e2["amount"] = Fraction(str(cm["num"])); e2["amount_kind"] = "number"
                        if cm.get("kind") != "money" and T[c.i].upos in ("NOUN", "PROPN"):
                            e2["thing"] = E.of_filler(cm)     # "6 red pens and 4 blue pens"
                        events.append(e2)
    # ---- replay with linear expressions: an unknown stock is a variable; later statements give equations
    states, eqs = [], []
    stock = {}
    kept = {}

    def base_keep(ev):
        return ev["pred"].split()[0] in ("keep", "save", "set")
    nvar = [0]

    def var(name):
        nvar[0] += 1
        return {"%s#%d" % (name, nvar[0]): Fraction(1)}, Fraction(0)

    def add(x, y, k=1):
        (cx, bx), (cy, by) = x, y
        c = dict(cx)
        for v, a_ in cy.items():
            c[v] = c.get(v, 0) + k * a_
        return {v: a_ for v, a_ in c.items() if a_ != 0}, bx + k * by

    def scale(x, p):
        return {v: a_ * p for v, a_ in x[0].items()}, x[1] * p

    def const(v):
        return {}, Fraction(v)

    def setq(o, t, expr, when):
        stock[(o, t)] = expr
        states.append({"after_sent": when, "owner": o, "thing": t, "_expr": expr})

    def holder(t, exclude):
        hs = [k[0] for k, e in stock.items() if k[1] == t and k[0] != exclude and e is not None]
        return hs[-1] if hs else None

    for ev in events:
        o, r, t, a_, k = ev["agent"], ev["recipient"], ev["thing"], ev["amount"], ev["amount_kind"]
        s_ = ev["sent"]
        if ev["type"] == "has" and ev.get("members") and k == "number" and ev.get("each_member"):
            for m_ in ev["members"]:
                setq(m_, t, const(a_), s_)       # "Sam and Leo each had 10 cards"
            continue
        if ev["type"] == "has" and ev.get("already") and k == "number" and o is not None and (o, t) in stock:
            setq(o, t, add(stock[(o, t)], const(a_)), s_)      # "He already had 9": added to what came in
            continue
        if ev["type"] == "has" and base_keep(ev) and k == "number" and o is not None and (o, t) in stock:
            kept[(o, t)] = Fraction(a_)        # "kept 12 and put the rest in a box"
            continue
        if ev["type"] == "has" and ev.get("members") and k == "number":
            parts = []
            for m_ in ev["members"]:
                if (m_, t) not in stock:
                    setq(m_, t, var(m_ + t), s_)
                parts.append(stock[(m_, t)])
            tot = const(0)
            for x in parts:
                tot = add(tot, x)
            eqs.append((tot, Fraction(a_)))
            continue
        if ev["type"] == "has" and o is not None and k == "number" and E.get(o)["kind"] == "thing" \
                and re.search(r"\b(each|every|per)\b", ev.get("text", "")):
            # "Each box held 8 crayons": whoever holds the boxes holds 8 crayons per box
            for (h, c_), e_ in list(stock.items()):
                if c_ == o and e_ is not None and E.get(h)["kind"] in ("person", "group", "place"):
                    setq(h, t, add(stock.get((h, t), const(0)), scale(e_, Fraction(a_))), s_)
            continue
        if ev.get("relative") and o is not None:
            rl = ev["relative"]
            oth = next((e_["id"] for e_ in E.list if _low(e_["name"]) == rl["other"] or
                        _low(e_["name"]).split()[0:1] == [rl["other"]]), None)
            if oth is not None:
                if (oth, t) not in stock:
                    stock[(oth, t)] = var(oth + t)
                base_ = stock[(oth, t)]
                v_ = rl["value"]
                if rl["type"] == "more":
                    rel_expr = add(base_, const(v_), -1 if rl["inverse"] else 1)
                else:
                    rel_expr = scale(base_, 1 / v_ if rl["inverse"] else v_)
                if ev["type"] == "has":
                    if (o, t) in stock and stock[(o, t)] is not None:
                        c_, b_ = add(stock[(o, t)], rel_expr, -1)
                        eqs.append(((c_, b_), Fraction(0)))
                    setq(o, t, rel_expr, s_)
                else:
                    setq(o, t, add(stock.get((o, t), const(0)), rel_expr), s_)
                ev["amount_kind"] = "relative"
                ev["_amt"] = rel_expr
                continue
        if ev["type"] == "has":
            if o is None:
                continue
            if k == "number":
                if (o, t) in stock:
                    eqs.append((stock[(o, t)], Fraction(a_)))
                setq(o, t, const(a_), s_)
            elif (o, t) not in stock:
                setq(o, t, var(o + t), s_)
            continue
        if ev["type"] == "moves" and k in ("rest", "proportion") or ev["type"] == "moves" and k == "number" and a_ != 1:
            ev["type"] = "gives"                 # a counted amount put somewhere: it leaves its holder
            if o is None or (o, t) not in stock:
                h = holder(t, r)
                if h is not None:
                    o = ev["agent"] = h
        if ev["type"] == "moves":
            for key in [key for key in stock if key[1] == t]:
                setq(key[0], t, const(0), s_)
            if r is not None:
                setq(r, t, const(1), s_)
            continue
        if ev["type"] == "gains" and k == "number" and a_ == 1 and o is not None and \
                any(key[1] == t and key[0] != o and e_ is not None for key, e_ in stock.items()):
            ev["type"] = "moves"; ev["recipient"] = o; r = o      # "Ben picked up the key": he becomes its holder
            for key in [key for key in stock if key[1] == t]:
                setq(key[0], t, const(0), s_)
            setq(o, t, const(1), s_)
            continue
        # whose stock changes: a doer without any stock of the thing acts on its holder's ("her sister ate a quarter")
        if ev["type"] in ("loses", "gives") and (o is None or (o, t) not in stock):
            h = holder(t, r)
            if h is not None:
                o = ev["agent"] = h if o is None or ev["type"] == "loses" else o
        if ev["type"] == "gains" and (o, t) not in stock and re.search(r"\bmore\b", ev.get("text", "")):
            # "Mom added 8 more cookies to the jar", "the farmer bought 8 more": the container or place holding them gains
            h = holder(t, None)
            if h is not None and (o is None or E.get(h)["kind"] in ("place", "thing")):
                o = ev["agent"] = h
        if o is not None and (o, t) not in stock:
            stock[(o, t)] = const(0) if ev["type"] == "gains" else var(o + t)
        have = stock.get((o, t)) if o is not None else None
        if k == "proportion" and have is not None:
            amt = scale(have, Fraction(a_))
        elif k == "rest" and have is not None:
            amt = add(have, const(kept.pop((o, t), 0)), -1)
        elif k == "number":
            amt = const(Fraction(a_) * ev.get("per_member", 1))
        else:
            amt = None
        if amt is None:
            ev["amount_value"] = None
            if o is not None:
                setq(o, t, var(o + t), s_)
            if ev["type"] == "gives" and r is not None:
                setq(r, t, var(r + t), s_)
            continue
        ev["_amt"] = amt
        if ev.get("share_among"):
            ev["_each"] = scale(amt, Fraction(1, ev["share_among"]))
        if ev["type"] in ("gains", "loses") and (o is None or have is None):
            continue
        if ev["type"] == "gives":
            if o is not None:
                setq(o, t, add(have, amt, -1), s_)
            if r is not None:
                rh = stock.get((r, t), const(0))
                setq(r, t, add(rh, amt), s_)
        elif ev["type"] == "gains":
            setq(o, t, add(have, amt), s_)
        elif ev["type"] == "loses":
            setq(o, t, add(have, amt, -1), s_)
    sol = _solve(eqs)
    firsts = {}
    for st in states:
        firsts.setdefault((st["owner"], st["thing"]), st)
    for ev in events:
        if ev["type"] == "has" and not ev.get("members"):
            st = firsts.get((ev["agent"], ev["thing"]))
            if st is not None and st["after_sent"] == ev["sent"] and not any(
                    e2["sent"] < ev["sent"] and e2["thing"] == ev["thing"] and ev["agent"] in (e2["agent"], e2["recipient"])
                    for e2 in events):
                states.insert(0, {"after_sent": -1, "owner": st["owner"], "thing": st["thing"], "_expr": st["_expr"]})
                firsts[(ev["agent"], ev["thing"])] = None

    def value(expr):
        if expr is None:
            return None
        c, b_ = expr
        tot = b_
        for v, a_ in c.items():
            if v not in sol:
                return None
            tot += a_ * sol[v]
        return _num(tot)

    for st in states:
        st["quantity"] = value(st.pop("_expr"))
    for ev in events:
        if "_amt" in ev:
            ev["amount_value"] = value(ev.pop("_amt"))
        if "_each" in ev:
            ev["each_value"] = value(ev.pop("_each"))
    # initial stocks solved backwards ("at first")
    for (o, t), e in list(stock.items()):
        first = [st for st in states if st["owner"] == o and st["thing"] == t]
        for v in (e[0] if e else {}):
            pass
    for v, val in sol.items():
        o_t = v.split("#")[0]
        for (o, t) in stock:
            if o + t == o_t and not any(st["owner"] == o and st["thing"] == t and st["after_sent"] == -1 and
                                        st["quantity"] is not None for st in states):
                states.insert(0, {"after_sent": -1, "owner": o, "thing": t, "quantity": _num(val)})
    for ev in events:
        ev["amount"] = _num(ev["amount"])
    q = _question(question, E, events, states, len(trees)) if question else None
    # Check before answering: every number the story states must have been used by some event,
    # and a count must come out as a whole, non-negative number. Otherwise the reading is incomplete
    # and the answer is withheld (kept as "unchecked_answer" for callers who want it anyway).
    used = []
    for ev in events:
        if ev.get("amount") is not None and ev.get("amount_kind") in ("number", "relative") and not ev.get("_derived"):
            used.append(Fraction(str(ev["amount"])))
        if ev.get("amount") is not None and ev.get("amount_kind") == "proportion":
            p_ = Fraction(str(ev["amount"])).limit_denominator(1000)
            used += [p_ * 100, p_.numerator, p_.denominator, Fraction(1) / p_ if p_ else 0]
        if ev.get("factor"):
            used.append(Fraction(ev["factor"]))
        for k in ("per_member", "share_among"):
            if ev.get(k):
                used.append(Fraction(ev[k]))
        if ev.get("relative"):
            used.append(Fraction(ev["relative"]["value"]))
    stated = []
    from .quantity import number as _number
    for T in trees:
        for w in T.w:
            if w.upos == "NUM" or w.form[:1].isdigit():
                v = _number(w)
                if v is not None:
                    stated.append(Fraction(str(v)))
    missing = [v for v in stated if v not in used and v * 1 not in [u * 1 for u in used]]
    check = {"numbers_stated": len(stated), "numbers_unused": len(missing)}
    if q is not None:
        rel_ev = [e.get("conf") for e in events if e["thing"] == q.get("thing") and e.get("conf") is not None]
        check["min_event_confidence"] = round(min(rel_ev), 3) if rel_ev else None
        q["check"] = check
        a = q.get("answer")
        bad = bool(missing) and q.get("asks") in ("quantity", "amount")
        if isinstance(a, (int, float)) and (a < 0 or (q.get("asks") in ("quantity", "amount") and
                                                      _low((E.get(q["thing"]) if q.get("thing") else {}).get("name")) != "dollar"
                                                      and float(a) != int(a))):
            bad = True
        if bad and a is not None:
            q["unchecked_answer"], q["answer"] = a, None
    return {"entities": E.list, "events": events, "states": states, "question": q, "sentences": len(trees)}


def _solve(eqs):
    """Solve linear equations [(expr, value)] exactly; returns {var: value} for determined variables."""
    vars_ = sorted({v for (c, b), _ in eqs for v in c})
    rows = [[c.get(v, Fraction(0)) for v in vars_] + [Fraction(val) - b] for (c, b), val in eqs]
    piv, r0 = [], 0
    for col in range(len(vars_)):
        p = next((i for i in range(r0, len(rows)) if rows[i][col] != 0), None)
        if p is None:
            continue
        rows[r0], rows[p] = rows[p], rows[r0]
        pv = rows[r0][col]
        rows[r0] = [x / pv for x in rows[r0]]
        for i in range(len(rows)):
            if i != r0 and rows[i][col] != 0:
                f = rows[i][col]
                rows[i] = [a - f * b for a, b in zip(rows[i], rows[r0])]
        piv.append(col); r0 += 1
    out = {}
    for k, col in enumerate(piv):
        if all(rows[k][j] == 0 for j in range(len(vars_)) if j != col):
            out[vars_[col]] = rows[k][-1]
    return out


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
        if not cands:
            cands = [e for e in E.list if _low(e["name"]).endswith(" " + h) or h.endswith("s") and _low(e["name"]).endswith(" " + h[:-1])]
            if len(cands) > 1:
                cands = []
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
    thing = None
    m_ = re.search(r"\bhow (many|much) ((?:[a-z]+ ){0,3}?[a-z]+)(?= (?:do|does|did|are|is|was|were|will|can|could|should|has|have|had|of|in|on|at)\b)", low)
    if m_:
        words = m_.group(2).split()
        cands_ = []
        for k_ in range(len(words)):
            nm = " ".join(words[k_:])
            forms_ = {nm, nm[:-1] if nm.endswith("s") else nm, nm[:-2] if nm.endswith("es") else nm,
                      nm[:-3] + "y" if nm.endswith("ies") else nm}
            for e in E.list:
                if e["kind"] == "thing" and _low(e["name"]) in forms_ and e["id"] not in cands_:
                    cands_.append(e["id"])
        # "pieces of gum": the noun after "of" names the thing too
        m2 = re.search(r"\bof ([a-z]+)", low[m_.end():m_.end() + 20])
        if m2:
            cands_ += [e["id"] for e in E.list if e["kind"] == "thing" and _low(e["name"]) in (m2.group(1), m2.group(1).rstrip("s"))]
        withstate = [c for c in cands_ if any(st["thing"] == c for st in states)]
        thing = (withstate or cands_ or [None])[0]
    if thing is None and asks.get("type") == "NUMBER" and asks.get("lat"):
        thing = ent_of({"head": asks["lat"]}, ("thing",))
    if thing is None and th is not None and not th.get("wh"):
        thing = ent_of(th)
    if thing is None and asks.get("unit"):
        thing = ent_of({"head": asks["unit"]})
    if thing is None and ("money" in low or "$" in low or "dollars" in low or "how much" in low):
        thing = E.by_name.get("dollar")
    owner = None
    for r in ("agent", "recipient", "theme", "location", "goal"):
        if r in ro and not ro[r].get("wh") and (r not in ("theme",) or asks.get("role") != "theme"):
            owner = ent_of(ro[r], ("person", "group", "place"))
            if owner == thing:
                owner = None
            if owner:
                break
    if owner is None:
        for e in E.list:
            if e["kind"] in ("person", "group") and re.search(r"\b%s\b" % re.escape(_low(e["name"])), low):
                owner = e["id"]
                break
    named = [x for r in ("agent", "recipient") for x in [ro.get(r)] if x and not x.get("wh") and
             (x.get("upos") == "PROPN" or (x.get("head") or "")[:1].isupper())]
    if owner is None and not named:
        people = [e for e in E.list if e["kind"] in ("person", "group")]
        if len(people) == 1:
            owner = people[0]["id"]          # "How many does she have now?" with one person in the story
    out["owner"], out["thing"] = owner, thing
    verb = f["pred"].split()[0]
    if verb not in HAVE and verb not in ("do", "leave", "remain", "stay", "be") and \
            not re.search(r"\b(left|now|have|has|had|remain|remaining|stay|stayed)\b", low):
        out["asks"] = "amount"
        inv = [e for e in events if e["thing"] == thing and (e["agent"] == owner or e["recipient"] == owner or owner is None)
               and e["type"] != "has"]
        evs = [e for e in inv if e["pred"] == f["pred"] or e["pred"].split()[0] == verb]
        if not evs:
            # converse wording ("how many did the shelter get" about "were given to a shelter"): the owner's role decides
            gets = verb in GAIN or verb in ("get", "receive", "take", "win", "earn", "collect")
            evs = [e for e in inv if (e["recipient"] == owner if gets else e["agent"] == owner)] if owner else inv
            if len({e["sent"] for e in evs}) > 1:
                evs = [e for e in evs if e["sent"] == evs[-1]["sent"]]
        if evs and re.search(r"\beach\b", low) and all(e.get("each_value") is not None for e in evs):
            out["after_sent"] = evs[-1]["sent"]
            out["answer"] = evs[-1]["each_value"]
            return out
        if evs:
            out["after_sent"] = evs[-1]["sent"]
            out["answer"] = sum(e.get("amount_value") or 0 for e in evs) if all(e.get("amount_value") is not None for e in evs) else None
        return out
    out["asks"] = "quantity"
    out["answer"] = _state_at(states, owner, thing, out["after_sent"]) if owner and thing else None
    return out
