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
import os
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
LOCATED = {"be", "start", "start out", "sit", "lie", "stand", "hang", "rest", "stay", "remain", "lay", "wait", "sit there"}
PUT_DOWN = {"put", "set", "set down", "put down", "drop", "leave", "place", "lay", "lay down", "dump", "toss", "abandon", "forget"}
TAKE = {"take", "grab", "remove", "get", "pick", "scoop", "pull", "help", "snatch"}
CARRY = {"carry", "bring", "take", "haul", "lug", "wheel", "drag", "tote", "ferry"}
ROOMS = {"kitchen", "garden", "garage", "bedroom", "bathroom", "hallway", "hall", "office", "study", "attic", "basement",
         "cellar", "porch", "yard", "backyard", "shed", "living", "lounge", "den", "library", "classroom", "park", "school",
         "shop", "store", "market", "barn", "field", "beach", "car", "house", "home", "room", "cafe", "lab", "studio",
         "patio", "balcony", "pantry", "laundry", "workshop", "gym", "hallway", "stairs", "upstairs", "downstairs"}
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
        if kind_hint in ("thing", None) and (f.get("upos") == "NUM" or hl in ("rest", "remainder", "more", "fewer", "less", "what", "those", "these", "many", "much", "some", "them", "they", "hers", "his", "theirs", "mine", "ours", "yours", "all", "half", "each", "other", "both",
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
        elif kind == "place" and mod and mod not in name:
            T_ = self.tree_of.get(f.get("sent"))
            if T_ is not None and any(c.deprel == "compound" for c in T_.children(f["i"])):
                name = mod + " " + name         # "the laundry room" and "the living room" are different rooms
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
        if self.get(eid)["kind"] == "thing" and _low(self.get(eid)["name"]) != "dollar" and kind_hint in (None, "thing"):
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
    if _low(f.get("head")) in ("none", "nothing") or txt in ("none", "nothing", "no"):
        return Fraction(0), "number"
    m = re.search(r"\ball but (\w+)", txt)
    if m:
        from .quantity import NUMWORD
        v = NUMWORD.get(m.group(1)) if not m.group(1).isdigit() else int(m.group(1))
        if v is not None:
            return Fraction(v), "allbut"
    if re.search(r"\b(rest|remaining|remainder|leftover|left over|all of them|all of it|everything|all)\b", txt):
        return None, "rest"
    return None, "unknown"


def _reading(trees, frames, chains, question, qframe):
    """One reading of the passage: entities, events, replayed states, the question's answer and the
    constraint penalties that score how consistent this reading is."""
    E = Entities(chains)
    ants = coref(trees)
    nonnum = not stated_numbers(trees)        # an object story: every object is a single item
    tree_of = {T.w[0].sent: T for T in trees}
    E.tree_of = tree_of
    events = []
    rels_by_sent = {}
    ctx = {}
    for T in trees:
        try:
            for r_ in relations_in(T, ants, ctx):
                if r_.get("type") in ("more", "times") and r_.get("subject") and r_.get("than"):
                    if _low(r_["than"]) in ("he", "she", "they", "him", "her", "them"):
                        r_ = dict(r_); r_["than_pron"] = True
                    rels_by_sent.setdefault(T.w[0].sent, []).append(r_)
        except Exception:
            pass
    last_amount = {}
    for fr in frames:
        T = tree_of[fr["sent"]]
        ro = fr["roles"]
        base = fr["pred"].split()[0]
        if fr["pred"] == "be" and fr.get("kind") != "predication" and any(
                f2["sent"] == fr["sent"] and f2.get("event") == "exist" for f2 in frames):
            continue                          # "There were 40 fish": the existential frame covers it
        loc0 = ro.get("location") or ro.get("goal")
        subj0 = ro.get("theme") or ro.get("agent")
        if not fr["neg"] and loc0 is not None and subj0 is not None and fr["pred"].split()[0] in LOCATED and \
                subj0.get("num") is None and fr.get("event") != "exist" and \
                not (subj0.get("pron") and subj0.get("type") in PERSON_KINDS) and subj0.get("type") not in PERSON_KINDS:
            t0 = E.of_filler(subj0)
            if t0 is not None and E.get(t0)["kind"] == "thing":
                events.append({"sent": fr["sent"], "pred": fr["pred"], "agent": None, "recipient": E.of_filler(loc0, "place"),
                               "thing": t0, "amount": Fraction(1), "amount_kind": "number", "type": "moves",
                               "text": " ".join(w.form.lower() for w in T.w)})
                continue
        if fr["neg"] or fr.get("kind") == "predication" and fr["event"] not in ("exist",):
            continue
        if fr["i"] <= len(T.w) and (T[fr["i"]].deprel in ("acl:relcl",) or any(
                c.deprel.startswith("nsubj") and c.form.lower() in ("what", "which", "that", "who") for c in T.children(fr["i"]))):
            continue                          # "a third of what was left": a description, not an event
        ins = ro.get("instrument")
        if fr.get("via") == "use" and ins is not None and (ins.get("num") is not None or ins.get("proportion") is not None):
            prop_ = ins.get("num") is None
            events.append({"sent": fr["sent"], "pred": "use", "agent": E.of_filler(ro.get("agent"), "person"), "recipient": None,
                           "thing": E.of_filler(ins),
                           "amount": Fraction(str(ins["proportion"])).limit_denominator(1000) if prop_ else Fraction(str(ins["num"])),
                           "amount_kind": "proportion" if prop_ else "number",
                           "type": "loses", "text": " ".join(w.form.lower() for w in T.w)})
            continue
        if ro.get("agent") is None and fr["i"] <= len(T.w) and T[fr["i"]].deprel == "conj":
            hd = T[fr["i"]].head
            sj = [c for c in T.children(hd) if c.deprel == "nsubj"] if hd else []
            if sj:
                from .roles import mention
                ro = dict(ro); ro["agent"] = mention(T, sj[0].i, ants)   # "Kemal is 10 and has 3 more books"
        ag = E.of_filler(ro.get("agent"), "person")
        if base in ("share", "divide", "split", "distribute") and "recipient" not in ro and ro.get("beneficiary"):
            ro = dict(ro); ro["recipient"] = ro.pop("beneficiary")       # "shared them among her 4 friends"
        rc = E.of_filler(ro.get("recipient"), "person")
        th = ro.get("theme")
        am = ro.get("amount")
        goal = ro.get("goal") or (ro.get("location") if base in MOVE else None)
        if ro.get("goal") and ro.get("location") and base in MOVE and (ro["location"].get("i") or 99) < (ro["goal"].get("i") or 99) \
                and ro["location"].get("sent") == fr["sent"]:
            goal = ro["location"]              # "behind the curtain in the living room": the curtain
        qty_f = th if (th and (th.get("num") is not None or th.get("proportion") is not None or
                               _low(th.get("head")) in ("none", "nothing") or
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
        gl_ = ro.get("goal") or (ro.get("location") if base in ("go", "walk", "run", "come", "return", "move", "head", "hurry",
                                                                  "rush", "wander", "drive", "ride", "travel", "enter") else None)
        if thing is None and th is None and ag is not None and gl_ is not None and E.get(ag)["kind"] in ("person", "group") and \
                base in ("go", "walk", "run", "come", "return", "move", "head", "hurry", "rush", "wander", "drive", "ride",
                         "travel", "enter", "journey", "stroll", "march", "dash", "climb", "hop", "skip", "jog", "race"):
            # "Omar walked to the garage": where a person is, for objects they carry
            events.append({"sent": fr["sent"], "pred": fr["pred"], "agent": ag, "recipient": E.of_filler(gl_, "place"),
                           "thing": ag, "amount": Fraction(1), "amount_kind": "number", "type": "moves",
                           "text": " ".join(w.form.lower() for w in T.w)})
            continue
        if thing is None:
            rl = [r_ for r_ in fr.get("relations") or [] if r_.get("type") in ("more", "times") and r_.get("thing")]
            if not rl:
                continue
            thing = E.of_filler({"head": rl[0]["thing"], "sent": None, "i": None})
        if th is not None and _low(th.get("head")) in ("more", "fewer", "less", "many", "much") and E.last_thing is not None:
            thing = E.last_thing             # "Mila baked 6 more than Sofia"
        elif th is not None and th.get("upos") == "PROPN" and E.get(thing)["kind"] != "thing" and E.last_thing is not None:
            thing = E.last_thing
        pack_mult = None
        if th is not None and th.get("num") is not None and th.get("sent") == fr["sent"] and th.get("i") and th["i"] <= len(T.w):
            for c in T.children(th["i"]):
                if c.deprel.startswith("nmod") and any(g.form.lower() == "with" for g in T.children(c.i)) and \
                        re.search(r"\b(each|every)\b", " ".join(w.form.lower() for w in T.w)):
                    from .roles import mention
                    inner = mention(T, c.i, ants)
                    if inner.get("num") is not None:
                        pack_mult = Fraction(str(th["num"]))
                        thing = E.of_filler(inner)              # "2 packs with 10 stickers in each"
                        th = dict(inner)
                        qty_f = th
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
        if qty_f is None and th is not None and th.get("sent") == fr["sent"] and th.get("i") and th["i"] <= len(T.w) and \
                T[th["i"]].xpos == "NNS" and not any(c.deprel in ("det", "nmod:poss", "nummod") for c in T.children(th["i"])) \
                and base not in MOVE and base not in GIVE and not rc:
            continue                          # "they collected conkers in the park": no amount, no change we can track
        if pack_mult is not None and val is not None:
            val = val * pack_mult
        if nonnum and (val is None or akind in ("item", "unknown", "rest")):
            val, akind = Fraction(1), "number"
        if nonnum and base in ("use", "read", "fold", "open", "wear", "play", "check", "hold", "keep", "carry", "share", "see",
                               "look", "watch", "borrow", "find", "search", "notice"):
            if base in ("hold", "keep", "carry", "find", "borrow") and goal is None:
                pass
            elif goal is None:
                continue                       # "Amy used them first": nothing changes hands
        ev = {"conf": fr.get("confidence"), "sent": fr["sent"], "pred": fr["pred"], "agent": ag, "recipient": rc, "thing": thing, "amount": val,
              "text": " ".join(w.form.lower() for w in T.w), "amount_kind": akind, "type": None, "factor": factor_used}
        if fr["event"] == "exist":
            loc = ro.get("location")
            ev["type"] = "has"; ev["agent"] = E.of_filler(loc, "place") if loc else None
        elif goal is not None and base in CARRY and qty_f is None and ag is not None and \
                E.get(ag)["kind"] in ("person", "group") and os.environ.get("NNSTRUCT_CARRY", "person") == "person" \
                and (goal.get("type") == "PLACE" or _low(goal.get("head")) in ROOMS):
            # "carried the mug to the kitchen": the person holds it and is now in the kitchen
            ev["type"] = "moves"; ev["recipient"] = ag
            events.append(ev)
            events.append({"sent": fr["sent"], "pred": fr["pred"], "agent": ag, "recipient": E.of_filler(goal, "place"),
                           "thing": ag, "amount": Fraction(1), "amount_kind": "number", "type": "moves", "text": ev["text"]})
            continue
        elif goal is not None and base in MOVE and qty_f is None:
            ev["type"] = "moves"; ev["recipient"] = E.of_filler(goal, "place")
        elif nonnum and goal is None and not rc and base in PUT_DOWN:
            ev["type"] = "moves"; ev["recipient"] = None; ev["here"] = True    # "set it down next to the machine"
        elif base in HAVE and not rc:
            ev["type"] = "has"
            if ag is None and fr["i"] <= len(T.w):
                sj = [c for c in T.children(fr["i"]) if c.deprel in ("nsubj",)]
                if sj:
                    from .roles import mention
                    ev["agent"] = E.of_filler(mention(T, sj[0].i, ants), "place")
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
        if af_ := ro.get("agent"):
            if af_.get("num") and re.search(r"\beach\b", ev["text"]) and ev["type"] in ("loses", "gains", "gives") \
                    and _low(af_.get("head")) not in ("each", "every"):
                ev["per_member"] = int(af_["num"])      # "The 3 teachers ate one cupcake each"
        # "Each of the 20 children ate 2 cupcakes": the doer is a group, the amount is per member
        af_ = ro.get("agent")
        if af_ and _low(af_.get("head")) in ("each", "every") and af_.get("sent") == fr["sent"] and af_.get("i"):
            of = [c for c in T.children(af_["i"]) if c.deprel.startswith("nmod")]
            if of:
                from .roles import mention
                gm = mention(T, of[0].i, ants)
                ev["agent"] = E.of_filler(gm, "person")
                if gm.get("num"):
                    ev["per_member"] = int(gm["num"])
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
            clause = set(T.subtree(fr["i"])) if fr["i"] <= len(T.w) else set()
            for c in (T.children(fr["i"]) if fr["i"] <= len(T.w) else []):
                if c.deprel in ("conj", "parataxis", "advcl") and c.upos in ("VERB", "AUX"):
                    clause -= set(T.subtree(c.i))
            for r_ in rels_by_sent.get(fr["sent"], []):
                subj, than = _low(r_["subject"]), _low(r_["than"])
                if r_.get("i") not in clause:
                    continue            # the comparative belongs to another clause of the sentence
                if r_.get("than_pron") and me == subj:
                    # "Marcus caught 4 more than he did": the person named before Marcus
                    prev_people = [e_ for e_ in E.list if e_["kind"] == "person" and e_["id"] != ag and e_["mentions"]
                                   and min(m_[0] for m_ in e_["mentions"]) <= fr["sent"]]
                    if prev_people:
                        than = _low(prev_people[-1]["name"])
                if me in (subj, than) and subj != than:
                    other = than if me == subj else subj
                    ev["relative"] = {"type": r_["type"], "value": Fraction(r_["value"]), "other": other,
                                      "inverse": me != subj}
                    break
        # buying with money: the money is spent ("bought a game for 35 dollars"), and the thing bought is gained
        if ev["type"] == "gains" and _low(E.get(thing)["name"]) == "dollar" and base in ("buy", "purchase", "order", "rent", "get", "pay"):
            ev["type"] = "loses"
            if th is not None and qty_f is am and ag is not None and th.get("sent") == fr["sent"]:
                it = E.of_filler(th)
                if it is not None and it != thing:
                    nb = Fraction(str(th["num"])) if th.get("num") is not None else Fraction(1)
                    events.append({"sent": fr["sent"], "pred": fr["pred"], "agent": ag, "recipient": None, "thing": it,
                                   "amount": nb, "amount_kind": "number", "type": "gains", "_derived": th.get("num") is None,
                                   "text": ev["text"]})
        # "shared them equally among her 4 friends": the group receives, each member a share
        wp = [c for c in T.children(fr["i"]) if c.deprel.startswith("obl") and any(g.form.lower() == "with" for g in T.children(c.i))] \
            if fr["i"] <= len(T.w) else []
        if base in ("share", "divide", "split") and wp and ev["recipient"] is None:
            from .roles import mention
            ev["type"], ev["recipient"] = "gives", E.of_filler(mention(T, wp[0].i, ants), "person")
            ev["half"] = True                  # "split all of her oranges evenly with her cousin": half each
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
        # "spent $6 on a ticket and $2.50 on a lemonade": every other sum of money in the clause is spent too
        if ev["type"] == "loses" and _low(E.get(thing)["name"]) == "dollar" and qty_f is not None and qty_f.get("i") \
                and fr["i"] <= len(T.w) and base in ("spend", "pay", "buy", "purchase", "use", "waste", "give", "lose", "donate"):
            from .roles import mention, is_money
            other_verbs = [w.i for w in T.w if w.upos == "VERB" and w.i != fr["i"] and w.deprel not in ("conj",)]
            inside = set(T.subtree(fr["i"])) - {x for ov in other_verbs for x in T.subtree(ov)}
            for w in T.w:
                if w.i in inside and w.i != qty_f["i"] and w.form == "$" or (w.i in inside and w.upos == "NUM" and
                                                                                 w.head and T[w.head].lemma.lower() in ("dollar", "cent", "buck")):
                    cm = mention(T, w.i if w.form == "$" else w.head, ants)
                    if cm.get("num") is not None and cm.get("i") != qty_f.get("i") and \
                            not any(e.get("_src") == (fr["sent"], cm.get("i")) for e in events):
                        e2 = dict(ev); e2["amount"] = Fraction(str(cm["num"])); e2["_src"] = (fr["sent"], cm.get("i"))
                        events.append(e2)
        # "spent $12 on a hat and $8 on socks": conjoined amounts are events of their own
        if qty_f is not None and qty_f.get("sent") == fr["sent"] and qty_f.get("i"):
            from .roles import mention
            sib = [c for c in T.children(fr["i"]) if c.deprel == "conj" and c.upos in ("SYM", "NUM") and
                   not any(g.deprel in ("nsubj", "obj") for g in T.children(c.i))] if fr["i"] <= len(T.w) else []
            for c in list(T.children(qty_f["i"])) + sib:
                if c.deprel == "conj":
                    cm = mention(T, c.i, ants)
                    if cm.get("num") is not None and not any(e.get("_src") == (fr["sent"], cm.get("i")) for e in events):
                        e2 = dict(ev); e2["amount"] = Fraction(str(cm["num"])); e2["amount_kind"] = "number"
                        e2["_src"] = (fr["sent"], cm.get("i")); e2["_conj"] = True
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

    def location_of(x):
        """Where a person (or object) is now: the last place that received them."""
        last = None
        for key, e_ in stock.items():
            if key[1] == x and e_ is not None and e_ == const(1) and E.get(key[0])["kind"] in ("place", "thing"):
                last = key[0]
        return last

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
        if ev["type"] == "has" and ev.get("_conj") and k == "number" and o is not None and (o, t) in stock \
                and any(st["after_sent"] == s_ and st["owner"] == o and st["thing"] == t for st in states):
            setq(o, t, add(stock[(o, t)], const(a_)), s_)      # "23 stamps from Canada and 17 from Mexico"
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
        if ev["type"] == "moves" and ev.get("here"):
            r = location_of(o) if o is not None else None
            ev["recipient"] = r
        if ev["type"] == "moves":
            for key in [key for key in stock if key[1] == t]:
                setq(key[0], t, const(0), s_)
            if r is not None:
                setq(r, t, const(1), s_)
            continue
        if nonnum and ev["type"] in ("gives", "gains", "loses") and k == "number" and a_ == 1:
            # an object story: the giver must hold the object (if someone else does, this reading is wrong)
            holders_ = [key[0] for key, e_ in stock.items() if key[1] == t and e_ is not None and e_ != const(0)]
            if ev["type"] == "gives" and o is not None and (o, t) not in stock:
                stock[(o, t)] = const(0) if holders_ else const(1)
            if ev["type"] == "gains" and o is not None:
                for key in [key for key in stock if key[1] == t and key[0] != o]:
                    setq(key[0], t, const(0), s_)
                setq(o, t, const(1), s_)
                ev["type"] = "moves"; ev["recipient"] = o
                continue
        if ev["type"] == "gains" and k == "number" and a_ == 1 and o is not None and \
                any(key[1] == t and key[0] != o and e_ is not None for key, e_ in stock.items()):
            ev["type"] = "moves"; ev["recipient"] = o; r = o      # "Ben picked up the key": he becomes its holder
            for key in [key for key in stock if key[1] == t]:
                setq(key[0], t, const(0), s_)
            setq(o, t, const(1), s_)
            continue
        if ev["type"] == "gains" and o is not None and (o, t) not in stock and ev["pred"].split()[0] in TAKE:
            h = holder(t, o)
            if h is not None and E.get(h)["kind"] in ("place", "thing"):
                ev["type"], ev["agent"], ev["recipient"] = "gives", h, o      # "Owen took 18" from the jar
                o, r = h, ev["recipient"]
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
        elif k == "allbut" and have is not None:
            amt = add(have, const(a_), -1)             # "ate all but 5 of them"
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
        if ev.get("half"):
            amt = scale(amt, Fraction(1, 2))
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
    sol, inconsistent = _solve(eqs, report=True)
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
    q = _question(question, E, events, states, len(trees), qframe,
                  [" ".join(w.form.lower() for w in T.w) for T in trees]) if question else None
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
        if ev.get("amount") is not None and ev.get("amount_kind") == "allbut":
            used.append(Fraction(str(ev["amount"])))
        if ev.get("factor"):
            used.append(Fraction(ev["factor"]))
        for k in ("per_member", "share_among"):
            if ev.get(k):
                used.append(Fraction(ev[k]))
        if ev.get("relative"):
            used.append(Fraction(ev["relative"]["value"]))
    stated = stated_numbers(trees)
    missing = list(stated)
    for u in used:
        if u in missing:
            missing.remove(u)
    check = {"numbers_stated": len(stated), "numbers_unused": len(missing)}
    # constraint penalties for the beam: unused numbers, negative or fractional counts, contradictory
    # statements, a question that can't be answered
    count_things = {e["id"] for e in E.list if e["kind"] == "thing" and _low(e["name"]) != "dollar"}
    neg = sum(1 for st in states if st["quantity"] is not None and st["quantity"] < 0)
    frac = sum(1 for st in states if st["quantity"] is not None and st["thing"] in count_things and float(st["quantity"]) != int(st["quantity"]))
    odd = sum(1 for ev in events if ev["type"] in ("moves", "gives") and ev.get("thing") and
              _low(E.get(ev["thing"])["name"]).split()[-1] in ODD_THINGS)
    pen = {"odd_thing": odd, "unused": len(missing), "negative": neg, "fraction": frac, "contradiction": int(inconsistent),
           "unanswered": int(q is None or (q.get("answer") is None))}
    check["penalty"] = pen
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
    covered = {ev["sent"] for ev in events}
    qpair = [st for st in states if q is not None and st["owner"] == q.get("owner") and st["thing"] == q.get("thing")]
    stats = {"sent_cover": len(covered) / max(1, len(trees)),
             "none_amounts": sum(1 for ev in events if ev.get("amount_value", ev.get("amount")) is None) / max(1, len(events)),
             "pron_entities": float(any(_low(e["name"]) in ODD_NAMES for e in E.list)),
             "q_pair_states": min(len(qpair), 3) / 3.0,
             "nonnum": float(nonnum), "n_numbers": min(len(stated), 6) / 6.0,
             "n_entities": min(len(E.list), 10) / 10.0}
    return {"entities": E.list, "events": events, "states": states, "question": q, "sentences": len(trees),
            "penalty": pen, "stats": stats}


DISTRACT_AFTER = {"years", "year", "o'clock", "pm", "am", "a.m.", "p.m.", "th", "st", "nd", "rd"}
DISTRACT_BEFORE = {"page", "room", "bus", "grade", "number", "no.", "age", "aged", "chapter", "floor", "level", "at",
                   "track", "gate", "seat", "platform", "route", "class"}
MONTHS = {"january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november",
          "december"}


def stated_numbers(trees):
    """Numbers the story states as amounts: digits and number words, leaving out years, ages, clock
    times, dates, page/room/bus numbers and ordinals, which are usually there only as background."""
    from .quantity import number as _number
    out = []
    for T in trees:
        for w in T.w:
            if not (w.upos == "NUM" or w.form[:1].isdigit()):
                continue
            v = _number(w)
            if v is None:
                continue
            low = [x.form.lower() for x in T.w]
            nxt = low[w.i] if w.i < len(low) else ""
            nxt2 = low[w.i + 1] if w.i + 1 < len(low) else ""
            prv = low[w.i - 2] if w.i >= 2 else ""
            if re.fullmatch(r"(1[89]|20)\d\d", w.form) and v >= 1800:
                continue                       # a year
            if ":" in w.form:
                continue                       # a clock time
            if nxt in DISTRACT_AFTER and not (nxt in ("years", "year") and nxt2 != "old"):
                continue                       # "8 years old", "at 3 pm"; "3 years" can still be a duration
            if prv in DISTRACT_BEFORE and (prv != "at" or nxt in ("pm", "am", "o'clock", ".")):
                continue
            if prv in MONTHS or nxt in MONTHS:
                continue
            if w.xpos == "JJ" or re.fullmatch(r"\d+(st|nd|rd|th)", w.form.lower()):
                continue                       # ordinals
            out.append(Fraction(str(v)))
    return out


ODD_NAMES = {"it", "they", "them", "he", "she", "her", "him", "rest", "more", "some", "all", "each", "many", "what", "both",
             "half", "one", "ones", "other", "others", "that", "this", "those", "these", "few", "none"}
ODD_THINGS = {"party", "evening", "morning", "afternoon", "night", "day", "week", "lunch", "breakfast", "dinner", "game",
              "trip", "school", "time", "turn", "it", "them", "way", "hike", "walk", "break", "recess", "practice"}
PENALTY_W = {"odd_thing": 1.0, "unused": 1.5, "negative": 3.0, "fraction": 2.0, "contradiction": 4.0, "unanswered": 2.0}


def _split(text):
    text = re.sub(r"\s+", " ", text.strip())
    sents = re.split(r"(?<=[.!?])\s+", text)
    qs = [s for s in sents if s.endswith("?")]
    question = qs[-1] if qs else None
    narrative = " ".join(s for s in sents if s is not question)
    return narrative, question


def _alt_tree(T):
    from .pipeline import Word
    if not T.w or T.w[0].head2 is None or all((w.head2, w.deprel2) == (w.head, w.deprel) for w in T.w):
        return None
    ws = []
    for w in T.w:
        d = w.as_dict(); d["head"], d["deprel"] = w.head2, w.deprel2
        ws.append(Word(**d))
    return Tree(ws)


def passage_state(text, beam=8, max_changes=3):
    """Entities, events, states and the question pointer for a multi-sentence passage (see module doc).

    Several readings are kept: each sentence can be read with the parser's best or runner-up tree,
    and each pronoun can refer to any of its top few candidate antecedents. Readings are searched
    with a beam (width `beam`, up to `max_changes` departures from the best single reading), each is
    replayed exactly, and they are ranked by the cost of their departures plus penalties for broken
    constraints (a stated number left unused, a negative or fractional count, contradictory totals,
    an unanswerable question). The result is the best reading, plus "beam" (a summary of the ranked
    readings) and "confidence" (the calibrated probability that the answer is right). beam=1 gives
    the single greedy reading."""
    from . import corefmodel
    narrative, question = _split(text)
    trees = [Tree(s) for s in parse(narrative, repair=True) if s]
    qframe = None
    if question:
        from . import frames as _frames
        qframe = _frames(question, main_only=True)

    def run(tree_alt=frozenset(), override=None, base=False):
        corefmodel.OVERRIDE = dict(override or {})
        try:
            ts = [(_alt_tree(T) or T) if T.w[0].sent in tree_alt else T for T in trees]
            fr = frames_from_trees(ts, _alt=not base)
            try:
                ch = corefmodel.chains(ts, passage=True)
            except Exception:
                ch = None
            r = _reading(ts, fr, ch, question, qframe)
        finally:
            corefmodel.OVERRIDE = {}
        r["_pen"] = sum(PENALTY_W[k] * v for k, v in r["penalty"].items())
        r["reading"] = {"runner_up_trees": sorted(tree_alt), "coref_override": sorted((override or {}).items())}
        return r

    best = run(base=True)
    best["_cost"] = 0.0
    hyps = [best]
    if beam > 1:
        edits = _edits(trees, corefmodel)
        seen = {(frozenset(), frozenset())}
        frontier = [(0.0, frozenset(), frozenset())]
        for depth in range(max_changes):
            cand = []
            for cost, ta, ov in frontier:
                for ecost, kind, payload in edits:
                    if kind == "tree" and payload in ta:
                        continue
                    if kind == "coref" and any(k == payload[0] for k, _ in ov):
                        continue
                    ta2 = ta | {payload} if kind == "tree" else ta
                    ov2 = ov | {payload} if kind == "coref" else ov
                    if (ta2, ov2) in seen:
                        continue
                    seen.add((ta2, ov2))
                    cand.append((cost + ecost, ta2, ov2))
            cand.sort(key=lambda x: x[0])
            scored = []
            for cost, ta, ov in cand[:beam * 2]:
                try:
                    r = run(ta, dict(ov))
                except Exception:
                    continue
                r["_cost"] = cost
                hyps.append(r)
                scored.append((cost + r["_pen"], cost, ta, ov))
            scored.sort(key=lambda x: x[0])
            frontier = [(c, ta, ov) for _, c, ta, ov in scored[:beam]]
            if not frontier:
                break
    for r in hyps:
        r["_total"] = r["_cost"] + r["_pen"]
    hyps.sort(key=lambda r: r["_total"])
    top = hyps[0]
    _attach_beam(top, hyps)
    return top


def _answer_of(r):
    q = r.get("question") or {}
    a = q.get("answer")
    if a is None:
        a = q.get("unchecked_answer")
    if isinstance(a, float):
        a = round(a, 6)
    if isinstance(a, str):
        a = next((_low(e["name"]) for e in r.get("entities", []) if e["id"] == a), a)   # ids differ between readings
    return a


def _attach_beam(top, hyps):
    import math
    ans = _answer_of(top)
    ws = [math.exp(-(r["_total"] - top["_total"])) for r in hyps]
    z = sum(ws)
    agree = sum(w for w, r in zip(ws, hyps) if _answer_of(r) == ans and ans is not None) / z if z else 0.0
    other = [r["_total"] for r in hyps[1:] if _answer_of(r) != ans]
    summary = {"n": len(hyps), "consistent": sum(1 for r in hyps if r["_pen"] == 0),
               "best_total": round(top["_total"], 3), "best_penalty": round(top["_pen"], 3),
               "best_cost": round(top["_cost"], 3),
               "margin": round((min(other) - top["_total"]) if other else 10.0, 3),
               "agree": round(agree, 3),
               "runner_up_same": bool(len(hyps) > 1 and _answer_of(hyps[1]) == ans),
               "answers": sorted({str(_answer_of(r)) for r in hyps})[:8]}
    top["beam"] = summary
    q = top.get("question")
    conf = passage_confidence(top)
    top["confidence"] = conf
    if q is not None:
        q["confidence"] = conf
        a = q.get("answer")
        if a is not None and conf is not None and conf < ANSWER_THRESHOLD:
            q["unchecked_answer"], q["answer"] = a, None
            q["refused"] = "low confidence"
    for r in hyps:
        for k in ("_cost", "_pen", "_total"):
            r.pop(k, None)


def _edits(trees, corefmodel):
    """Departures from the best reading, with costs: the runner-up tree of a sentence (cheaper when
    the parser's beam margin was small) and the second or third antecedent of a pronoun (cost from
    the coreference model's score gap; the subject of the previous clause is made cheap)."""
    out = []
    for T in trees:
        if _alt_tree(T) is not None:
            m = T.w[0].margin if getattr(T.w[0], "margin", None) is not None else 20.0
            out.append((0.5 + min(3.0, m / 20.0), "tree", T.w[0].sent))
    try:
        ch = corefmodel.pronoun_choices(trees)
    except Exception:
        ch = {}
    tree_of = {T.w[0].sent: T for T in trees}
    prev_subj = {}
    for T in trees:
        subs = [w for w in T.w if w.deprel in ("nsubj", "nsubj:pass") and w.upos in ("PROPN", "NOUN", "PRON")]
        prev_subj[T.w[0].sent] = subs
    for key, cands in ch.items():
        T = tree_of.get(key[0])
        if T is None or T[key[1]].form.lower() not in ("he", "she", "him", "her", "his", "they", "them", "their", "it"):
            continue
        if len(cands) < 2:
            continue
        top = cands[0][0]
        psub = [(w.sent, w.i) for w in prev_subj.get(key[0] - 1, [])]
        for s_, ak in cands[1:3]:
            cost = 0.3 + max(0.0, (top - s_)) / 10.0
            if ak in psub and T[key[1]].deprel in ("nsubj", "nsubj:pass"):
                cost = min(cost, 0.3)          # a subject pronoun usually continues the previous subject
            out.append((min(cost, 4.0), "coref", (key, ak)))
    out.sort(key=lambda x: x[0])
    return out[:14]


ANSWER_THRESHOLD = 2.0 / 3.0       # answering pays +1 if right and -2 if wrong: answer when P(right) > 2/3
_PCONF = [None]


def passage_features(r):
    b = r.get("beam") or {}
    q = r.get("question") or {}
    pen = r.get("penalty") or {}
    f = {"bias": 1.0,
         "agree": b.get("agree", 0.0),
         "margin": min(b.get("margin", 0.0), 6.0) / 6.0,
         "runner_same": float(bool(b.get("runner_up_same"))),
         "consistent_share": b.get("consistent", 0) / max(1, b.get("n", 1)),
         "best_penalty": min(b.get("best_penalty", 0.0), 6.0) / 6.0,
         "unused": min(pen.get("unused", 0), 3) / 3.0,
         "asks=" + str(q.get("asks")): 1.0,
         "has_answer": float(q.get("answer") is not None or q.get("unchecked_answer") is not None),
         "n_events": min(len(r.get("events") or []), 12) / 12.0}
    for k, v in (r.get("stats") or {}).items():
        f["st_" + k] = float(v)
    return f


def passage_confidence(r):
    """Calibrated probability that the reading's answer is right (models/passage_conf.json, fitted by
    scripts/train_passage_conf.py). None without weights."""
    import json, math, os
    from .config import SHARED
    if _PCONF[0] is None:
        p = os.environ.get("NNSTRUCT_PCONF") or os.path.join(SHARED, "passage_conf.json")
        _PCONF[0] = json.load(open(p)) if os.path.exists(p) else {}
    W = _PCONF[0]
    q = r.get("question") or {}
    if not W or (q.get("answer") is None and q.get("unchecked_answer") is None):
        return None
    z = sum(W.get(k, 0.0) * v for k, v in passage_features(r).items())
    return 1.0 / (1.0 + math.exp(-max(-30, min(30, z))))


def _solve(eqs, report=False):
    """Solve linear equations [(expr, value)] exactly; returns {var: value} for determined variables
    (and, with report, whether the equations contradict each other)."""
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
    if report:
        bad = any(all(x == 0 for x in row[:-1]) and row[-1] != 0 for row in rows)
        return out, bad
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


TIME_WORDS = {"breakfast", "lunch", "lunchtime", "dinner", "supper", "noon", "midday", "recess", "break", "school", "practice",
              "morning", "afternoon", "evening", "night", "party", "game", "class", "monday", "tuesday", "wednesday", "thursday",
              "friday", "saturday", "sunday", "weekend", "week", "trip", "sale", "market", "movie", "shopping", "holiday", "picnic",
              "match", "race", "concert", "meeting", "visit", "ride", "hike"}


DAY_TIMES = {"breakfast", "lunch", "lunchtime", "dinner", "supper", "noon", "midday", "recess", "break", "morning",
             "afternoon", "evening", "night", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
             "weekend"}


def _clause_time(low, events, sent_texts, nsent):
    """The story time a question asks about, from "before/after/by/during/at X" in the question:
    X is an event ("before her uncle gave her the $5") or a time word ("after lunch", "on Tuesday")."""
    for m in re.finditer(r"\b(just |right )?(before|after|by the end of|by|during|at|on|in) (.+?)(?=\?|,|$)", low):
        t = _one_clause_time(m.group(2), m.group(3), events, sent_texts)
        if t is not None:
            return t
    return None


def _one_clause_time(rel, rest, events, sent_texts):
    words = re.findall(r"[a-z']+", rest)
    # an event clause: a word that is the past tense or base form of an event's verb
    from . import lemma as _lem
    for w in words:
        for cand in (_lem.lemmatise(w, "VBD", "VERB"), _lem.lemmatise(w, "VBN", "VERB"), w):
            hits = [e for e in events if e.get("pred", "").split()[0] == cand and e["type"] != "has"]
            if hits and rel in ("before", "after", "by"):
                e = hits[-1] if rel != "before" else hits[0]
                return e["sent"] - 1 if rel == "before" else e["sent"]
    tw = [w for w in words if w in DAY_TIMES or (w in TIME_WORDS and rel in ("before", "after", "during", "by", "by the end of"))]
    if not tw:
        return None
    t = tw[0]
    idx = [k for k, st in enumerate(sent_texts) if re.search(r"\b%s\b" % t, st)]
    if not idx:
        return None
    k = idx[0] if rel == "before" else idx[-1]
    says_before = re.search(r"\bbefore (the |her |his |their )?%s\b" % t, sent_texts[k])
    says_after = re.search(r"\bafter (the |her |his |their )?%s\b" % t, sent_texts[k])
    if rel in ("after", "by", "by the end of"):
        return k
    if rel == "before":
        return k if says_before else k - 1
    return k - 1 if says_after else k          # "during lunch", "at recess", "on Tuesday"


def _question(qtext, E, events, states, nsent, f=None, sent_texts=None):
    low = qtext.lower()
    out = {"text": qtext, "asks": None, "owner": None, "thing": None, "after_sent": nsent - 1, "answer": None}
    if f is None:
        return out
    out["frame"] = {"pred": f["pred"], "roles": {r: x.get("head") for r, x in f["roles"].items()}}
    if re.search(r"\b(at first|initially|originally|in the beginning|to begin with|at the start|started with|start with)\b", low):
        out["after_sent"] = -1
    else:
        ct = _clause_time(low, events, sent_texts or [], nsent)
        if ct is not None:
            out["after_sent"] = max(-1, min(nsent - 1, ct))
        elif re.search(r"\bbefore\b", low):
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
        def holder_at(x, when):
            last = {}
            for st in states:
                if st["thing"] == x and st["after_sent"] <= when:
                    last[st["owner"]] = st["quantity"]
            have = [o for o, q in last.items() if q]
            return have[-1] if have else None
        h = holder_at(out["thing"], out["after_sent"])
        # a person holding it: the answer is where that person is, when the story says
        seen = set()
        while h is not None and h not in seen and E.get(h)["kind"] in ("person", "group"):
            seen.add(h)
            h = holder_at(h, out["after_sent"])
        out["answer"] = h
        return out
    if low.startswith("who") or wh_role == "agent" and asks.get("type") == "PERSON":
        out["asks"] = "owner"
        out["thing"] = ent_of(th)

        def holder_at2(x, when):
            last = {}
            for st in states:
                if st["thing"] == x and st["after_sent"] <= when:
                    last[st["owner"]] = st["quantity"]
            have = [o for o, q in last.items() if q]
            return have[-1] if have else None
        h = holder_at2(out["thing"], out["after_sent"])
        seen = set()
        while h is not None and h not in seen and E.get(h)["kind"] == "thing":
            seen.add(h)
            h = holder_at2(h, out["after_sent"])    # the letter is in the bag, and Dora has the bag
        if h is None or E.get(h)["kind"] not in ("person", "group"):
            last = {}
            for st in states:
                if st["thing"] == out["thing"] and st["after_sent"] <= out["after_sent"]:
                    last[st["owner"]] = st["quantity"]
            have = [o for o, q in last.items() if q and E.get(o)["kind"] in ("person", "group")]
            h = have[-1] if have else None
        out["answer"] = h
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
    total_q = re.search(r"\b(altogether|in total|in all|combined|together|total)\b", low)
    people = [e["id"] for e in E.list if e["kind"] in ("person", "group")]
    # "How many more X did A have than B?": a difference
    mm = re.search(r"\bhow (many|much) (more|fewer|less)\b.*\bthan\b(.*)", low)
    if mm:
        other = None
        for e in E.list:
            if e["kind"] in ("person", "group") and re.search(r"\b%s\b" % re.escape(_low(e["name"])), mm.group(3)):
                other = e["id"]
        if owner is not None and other is not None and thing is not None:
            a1 = _state_at(states, owner, thing, out["after_sent"])
            a2 = _state_at(states, other, thing, out["after_sent"])
            if a1 is None or a2 is None:
                ev1 = [e.get("amount_value") for e in events if e["thing"] == thing and e["agent"] == owner and e["type"] in ("gains", "has")]
                ev2 = [e.get("amount_value") for e in events if e["thing"] == thing and e["agent"] == other and e["type"] in ("gains", "has")]
                if ev1 and ev2 and None not in ev1 + ev2:
                    a1, a2 = sum(ev1), sum(ev2)
            out["asks"] = "quantity"
            if a1 is not None and a2 is not None:
                out["answer"] = _num(abs(Fraction(str(a1)) - Fraction(str(a2))))
            return out
    if verb not in HAVE and verb not in ("do", "leave", "remain", "stay", "be") and \
            not re.search(r"\b(left|now|have|has|had|remain|remaining|stay|stayed)\b", low):
        out["asks"] = "amount"
        if total_q and (owner is None or E.get(owner)["kind"] == "group"):
            owner = None
        inv = [e for e in events if e["thing"] == thing and (e["agent"] == owner or e["recipient"] == owner or owner is None)
               and e["type"] != "has"]
        ct = _clause_time(low, events, sent_texts or [], nsent)
        if ct is not None and not total_q:
            inv = [e for e in inv if e["sent"] == max(ct, 0)] or inv     # "how many did she sell in the afternoon"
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
    if total_q and thing and (owner is None or E.get(owner)["kind"] == "group"):
        vals = [_state_at(states, p_, thing, out["after_sent"]) for p_ in people]
        vals = [v for v in vals if v is not None]
        out["answer"] = _num(sum(Fraction(str(v)) for v in vals)) if vals else None
        return out
    out["answer"] = _state_at(states, owner, thing, out["after_sent"]) if owner and thing else None
    return out
