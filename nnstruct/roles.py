"""Predicate-argument frames from dependency parses.

For each predicate the tree is read in *deep* terms, so voice and word order drop out:
  deep subject  = nsubj, or the by-phrase of a passive
  deep object   = obj, or nsubj:pass (or iobj-like when a passive keeps an object)
  deep iobj     = iobj
  pp:<prep>     = obl/nmod with its case word
Relative clauses, participles, control and coordination fill missing slots from the
noun or verb they attach to. VerbNet frames of the verb's classes (ranked by WordNet
sense frequency) name the roles; generic rules cover slots VerbNet doesn't. A last
layer makes the frame canonical: converse verbs (receive, buy from, borrow, learn
from, lose to) are turned round so the giver/seller/lender/teacher/winner is the
agent; money moves to amount; places of placement verbs become goals.

frame = {"event", "pred", "vn", "roles": {role: filler}, "numbers": {noun: n},
         "neg", "voice", "sent", "i"}; filler = {"head", "text", "i", "sent", "num"}
"""
import re

from . import verbnet as vn
from . import wordnet as wn

NUMWORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
            "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
            "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30,
            "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100,
            "thousand": 1000, "million": 1000000, "billion": 1000000000, "dozen": 12, "pair": 2, "couple": 2,
            "half": 0.5, "a": None, "an": None, "single": 1, "double": 2, "triple": 3, "score": 20,
            "once": 1, "twice": 2, "thrice": 3}
QUANT_NOUNS = {"dozen": 12, "pair": 2, "couple": 2, "score": 20, "hundred": 100, "thousand": 1000}
PERSON_PRON = {"i", "you", "he", "she", "we", "they", "me", "him", "her", "us", "them", "who", "whom",
               "myself", "yourself", "himself", "herself", "ourselves", "themselves", "someone", "somebody",
               "everyone", "everybody", "anyone", "nobody"}
TIME_WORDS = {"yesterday", "today", "tomorrow", "tonight", "now", "later", "earlier", "recently", "soon",
              "morning", "afternoon", "evening", "night", "weekend", "week", "month", "year", "day", "hour",
              "minute", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
              "january", "february", "march", "april", "may", "june", "july", "august", "september",
              "october", "november", "december", "christmas", "easter", "summer", "winter", "spring",
              "autumn", "fall", "noon", "midnight", "dawn", "dusk", "birthday", "holiday", "lunch",
              "breakfast", "dinner", "lunchtime", "party", "meeting", "game", "class", "school", "semester",
              "season", "decade", "century", "date", "time"}
MONEY_WORDS = {"dollar", "cent", "penny", "pound", "euro", "yen", "buck", "money", "cash", "quarter", "dime",
               "nickel", "rupee", "peso", "franc", "$", "£", "€", "¥"}
MEASURE_WORDS = {"mile", "kilometer", "kilometre", "km", "meter", "metre", "foot", "feet", "inch", "yard",
                 "pound", "ounce", "gram", "kilogram", "kg", "lb", "ton", "tonne", "liter", "litre", "gallon",
                 "quart", "pint", "cup", "hour", "minute", "second", "day", "week", "month", "year", "degree",
                 "percent", "%", "lap", "step", "block", "acre", "calorie", "mph"}
LIGHT_VERBS = {"make", "give", "take", "have", "do", "get", "pay", "offer"}
NEG_WORDS = {"not", "n't", "never", "no"}
PASSIVE_AUX = {"be", "get"}

# VerbNet roles -> frame roles
VNROLE = {"Agent": "agent", "Actor": "agent", "Cause": "agent", "Experiencer": "agent", "Pivot": "agent",
          "Co-Agent": "co-agent", "Patient": "theme", "Theme": "theme", "Topic": "theme", "Stimulus": "theme",
          "Product": "theme", "Result": "theme", "Material": "source", "Co-Theme": "theme", "Co-Patient": "theme",
          "Recipient": "recipient", "Beneficiary": "beneficiary", "Source": "source",
          "Initial_Location": "source", "Destination": "goal", "Goal": "goal", "Location": "location",
          "Instrument": "instrument", "Asset": "amount", "Extent": "amount", "Value": "amount",
          "Time": "time", "Trajectory": "location", "Attribute": "attribute", "Predicate": "attribute",
          "Proposition": "theme", "Initial_State": "attribute", "Final_State": "attribute", "Goal_": "goal",
          "Reflexive": None, "Duration": "time", "Path": "location", "Manner": None, "Frequency": None,
          "Subeventual_Time": "time", "Eventuality": "theme", "Context": None, "Circumstance": None}

# event names: WordNet verb lexicographer file, with overrides
LEX_EVENT = {"verb.possession": "transfer", "verb.motion": "move", "verb.consumption": "consume",
             "verb.creation": "create", "verb.communication": "communicate", "verb.perception": "perceive",
             "verb.contact": "contact", "verb.change": "change", "verb.competition": "compete",
             "verb.cognition": "think", "verb.social": "social", "verb.stative": "be", "verb.emotion": "feel",
             "verb.body": "body", "verb.weather": "weather"}
EVENT_OVERRIDE = {
    # commerce and money all count as transfer of possession
    "cost": "transfer", "spend": "transfer", "pay": "transfer", "buy": "transfer", "sell": "transfer",
    "purchase": "transfer", "earn": "transfer", "charge": "transfer", "rent": "transfer", "lend": "transfer",
    "loan": "transfer", "borrow": "transfer", "receive": "transfer", "get": "transfer", "obtain": "transfer",
    "give": "transfer", "hand": "transfer", "pass": "transfer", "donate": "transfer", "award": "transfer",
    "present": "transfer", "offer": "transfer", "send": "transfer", "mail": "transfer", "ship": "transfer",
    "deliver": "transfer", "accept": "transfer", "gain": "transfer", "acquire": "transfer", "refund": "transfer",
    "tip": "transfer", "collect": "transfer", "save": "transfer", "win": "compete", "beat": "compete",
    "defeat": "compete", "lose": "lose", "find": "find", "discover": "find",
    "teach": "communicate", "learn": "communicate", "tell": "communicate", "explain": "communicate",
    "drive": "move", "travel": "move", "go": "move", "walk": "move", "run": "move", "ride": "move",
    "fly": "move", "cycle": "move", "bike": "move", "swim": "move", "jog": "move", "hike": "move",
    "sail": "move", "journey": "move", "commute": "move", "bake": "create", "cook": "create", "make": "create",
    "build": "create", "knit": "create", "sew": "create", "write": "create", "paint": "create",
    "prepare": "create", "eat": "consume", "drink": "consume", "consume": "consume", "devour": "consume",
    "read": "read", "plant": "put", "put": "put", "place": "put", "set": "put", "hang": "put", "pour": "put",
    "fill": "put", "load": "put", "stack": "put", "sow": "put", "bury": "put", "hide": "put", "store": "put",
    "take": "take", "steal": "take", "grab": "take", "remove": "take", "withdraw": "take", "pick": "take",
    "see": "perceive", "watch": "perceive", "notice": "perceive", "spot": "perceive", "observe": "perceive",
    "help": "help", "assist": "help", "aid": "help", "throw": "throw", "toss": "throw", "hurl": "throw",
    "cut": "cut", "slice": "cut", "chop": "cut", "hit": "contact", "strike": "contact", "kick": "contact",
    "call": "communicate", "phone": "communicate", "ring": "communicate", "email": "communicate",
    "text": "communicate", "write to": "communicate", "warn": "communicate", "remind": "communicate",
}
PLACEMENT = {"put", "place", "set", "plant", "hang", "pour", "load", "stack", "sow", "bury", "hide", "store",
             "drop", "lay", "insert", "pack", "stuff", "fill", "spread", "sprinkle", "spray", "stick", "keep",
             "leave", "lean", "position", "park", "seat", "shelve", "file"}
# verbs whose surface subject receives (the giver, if named, is the agent)
CONVERSE_RECEIVE = {"receive", "get", "obtain", "borrow", "accept", "collect", "inherit", "win", "take",
                    "buy", "purchase", "acquire", "gain", "rent", "hire", "learn", "hear", "steal"}
# among those, the ones where the giver acts (so swap); take/steal keep the taker as agent
SWAP_ONLY_IF_GIVER = {"receive", "get", "obtain", "borrow", "accept", "collect", "inherit", "buy", "purchase",
                      "acquire", "gain", "rent", "hire", "learn", "hear"}
MONEY_TRANSFER = {"pay", "lend", "loan", "refund", "tip", "send", "give", "owe", "charge", "donate", "earn",
                  "spend", "cost", "borrow", "save", "raise", "collect", "receive", "get", "make", "win", "bet"}


# ---------------------------------------------------------------- tree helpers
class Tree:
    def __init__(self, words):
        self.w = words                      # list of pipeline.Word, 1-based i
        self.kids = {i: [] for i in range(len(words) + 1)}
        for x in words:
            self.kids[x.head].append(x.i)

    def __getitem__(self, i):
        return self.w[i - 1]

    def children(self, i, rel=None):
        out = [self[k] for k in self.kids.get(i, [])]
        if rel:
            out = [c for c in out if c.deprel == rel or (rel.endswith(":") and c.deprel.startswith(rel))]
        return out

    def child(self, i, *rels):
        for c in self.children(i):
            if c.deprel in rels or c.deprel.split(":")[0] in rels:
                return c
        return None

    def subtree(self, i):
        out, st = [], [i]
        while st:
            k = st.pop()
            out.append(k)
            st.extend(self.kids.get(k, []))
        return sorted(out)


def num_value(w):
    t = w.form.lower().replace(",", "")
    t = t.lstrip("$£€")
    try:
        v = float(t)
        return int(v) if v == int(v) else v
    except ValueError:
        pass
    if t in NUMWORDS and NUMWORDS[t] is not None:
        return NUMWORDS[t]
    m = re.fullmatch(r"(\w+)-(\w+)", t)
    if m and m.group(1) in NUMWORDS and m.group(2) in NUMWORDS and NUMWORDS[m.group(1)] and NUMWORDS[m.group(2)]:
        return NUMWORDS[m.group(1)] + NUMWORDS[m.group(2)]
    return None


def is_animate(T, i):
    w = T[i]
    low = w.form.lower()
    if low in PERSON_PRON:
        return True
    if w.upos == "PROPN":
        cats = wn.categories(w.lemma.lower()) if wn.has(w.lemma.lower(), "n") else set()
        return not cats or bool(cats & {"person", "organization", "group"}) or w.form[:1].isupper()
    if w.upos in ("NOUN",):
        c = wn.categories(w.lemma.lower())
        return bool(c & {"person", "organization", "animal"})
    return False


def noun_cats(w):
    if w.upos == "PROPN":
        return {"person"}
    return wn.categories(w.lemma.lower())


# ---------------------------------------------------------------- mentions
def mention(T, i, antecedents=None):
    """Filler for the argument headed by token i (resolves numbers, partitives, pronouns)."""
    w = T[i]
    num = None
    head = i
    # "3 of them", "three of the apples": NUM head with an of-nmod
    if w.upos == "NUM" or w.form.lower() in QUANT_NOUNS:
        of = [c for c in T.children(i) if c.deprel.startswith("nmod") and any(
            g.form.lower() == "of" for g in T.children(c.i, "case"))]
        if of:
            num = num_value(w) if w.upos == "NUM" else QUANT_NOUNS[w.form.lower()]
            head = of[0].i
    hw = T[head]
    if num is None:
        for c in T.children(head):
            if c.deprel in ("nummod", "nummod:gov") or (c.deprel == "det" and c.form.lower() in ("a", "an") and False):
                v = num_value(c)
                if v is not None:
                    num = v if num is None else num * v   # "two dozen"
            elif c.form.lower() in QUANT_NOUNS and c.deprel in ("nmod", "nmod:npmod", "compound", "amod", "det"):
                num = QUANT_NOUNS[c.form.lower()]
        # "a dozen eggs" parsed with dozen as head
        if hw.form.lower() in QUANT_NOUNS and hw.upos != "NUM":
            of = [c for c in T.children(head) if c.deprel.startswith("nmod")]
            if of:
                num = QUANT_NOUNS[hw.form.lower()] * (num or 1)
                head = of[0].i
                hw = T[head]
    if hw.upos == "NUM" and num is None:
        num = num_value(hw)
    text = " ".join(T[k].form for k in T.subtree(head) if T[k].deprel not in ("punct", "acl:relcl", "acl"))
    ref = None
    low = hw.form.lower()
    if hw.upos == "PRON" and antecedents is not None:
        ref = antecedents.get((hw.sent, head))
    if ref is not None:
        r = dict(ref)
        r["num"] = num if num is not None else None
        r["text"] = text
        r["pron"] = low
        return r
    if hw.upos == "PROPN":
        hd = hw.form
    elif hw.upos == "NUM":
        hd = str(num_value(hw)) if num_value(hw) is not None else low
    else:
        hd = hw.lemma.lower()
        if low in ("$", "£", "€"):
            hd = "dollar" if low == "$" else ("pound" if low == "£" else "euro")
    return {"head": hd, "text": text, "i": head, "sent": hw.sent, "num": num, "upos": hw.upos}


def coref(trees):
    """Map (sent, i) of personal pronouns to the filler of their most recent compatible antecedent."""
    out = {}
    seen = []   # (sent, i, filler, animate, plural)
    for T in trees:
        for w in T.w:
            low = w.form.lower()
            if w.upos == "PRON" and low in ("he", "him", "his", "she", "her", "hers", "it", "its", "they", "them",
                                             "their", "himself", "herself", "itself", "themselves"):
                want_anim = low not in ("it", "its", "itself")
                want_plural = low in ("they", "them", "their", "themselves")
                for s, i, f, anim, pl in reversed(seen):
                    if s == w.sent and i == w.i:
                        continue
                    if want_anim and low not in ("they", "them", "their", "themselves") and not anim:
                        continue
                    if not want_anim and anim:
                        continue
                    if want_plural and not (pl or anim):
                        continue
                    if want_plural and anim and not pl:
                        continue
                    if not want_plural and pl and not anim:
                        continue
                    out[(w.sent, w.i)] = f
                    break
                continue
            if w.upos in ("PROPN", "NOUN") and w.deprel not in ("compound", "flat") and not w.deprel.startswith("nmod:poss"):
                f = mention(T, w.i)
                seen.append((w.sent, w.i, f, is_animate(T, w.i), w.xpos in ("NNS", "NNPS")))
    return out


# ---------------------------------------------------------------- predicates and slots
def is_passive(T, v):
    if any(c.deprel in ("aux:pass", "nsubj:pass", "csubj:pass") for c in T.children(v.i)):
        return True
    if v.xpos == "VBN" and v.deprel in ("acl", "amod", "advcl", "xcomp") and not any(
            c.deprel.startswith("aux") for c in T.children(v.i)):
        return True
    return False


def prep_of(T, c):
    cs = [x for x in T.children(c.i) if x.deprel == "case"]
    if not cs:
        return None
    p = cs[0].form.lower()
    fx = [x.form.lower() for x in T.children(cs[0].i) if x.deprel == "fixed"]
    if fx:
        p = p + " " + " ".join(fx)
    if len(cs) > 1 and cs[1].i == cs[0].i + 1:   # "out of", "off of"
        p = p + " " + cs[1].form.lower()
    return p


def slots(T, v):
    """Deep slots of predicate token v: {slot: token index}. Slots: subj obj iobj pp:<p> tmod npadj."""
    out = {}
    passive = is_passive(T, v)
    kids = T.children(v.i)
    for c in kids:
        r = c.deprel
        if r in ("nsubj", "csubj", "nsubj:outer"):
            out.setdefault("subj", c.i)
        elif r in ("nsubj:pass", "csubj:pass"):
            out["pass_subj"] = c.i
        elif r == "obj":
            out.setdefault("obj", c.i)
        elif r == "iobj":
            out["iobj"] = c.i
        elif r in ("obl", "obl:agent", "obl:unmarked", "obl:tmod", "obl:npmod") or (r.startswith("obl")):
            p = prep_of(T, c)
            if (r == "obl:agent" or p == "by") and passive:
                out["subj"] = c.i
            elif p:
                out.setdefault("pp:" + p, c.i)
            elif r in ("obl:tmod",) or c.lemma.lower() in TIME_WORDS:
                out.setdefault("tmod", c.i)
            else:
                out.setdefault("npadj", c.i)
        elif r == "advmod" and c.form.lower() in ("yesterday", "today", "tomorrow", "tonight", "now", "later",
                                                  "earlier", "recently", "soon"):
            out.setdefault("tmod", c.i)
        elif r in ("advmod", "obl:npmod") and c.form.lower() in ("home", "here", "there", "downtown", "abroad",
                                                                  "away", "back", "upstairs", "downstairs"):
            out.setdefault("pp:to" if c.form.lower() in ("home", "downtown", "abroad") else "advloc", c.i)
    objs = [c for c in kids if c.deprel == "obj"]
    if len(objs) >= 2 and "iobj" not in out:
        out["iobj"], out["obj"] = objs[0].i, objs[1].i     # "sold Kim a pen"
    # PPs the parser hung on an argument noun that the verb licenses ("bought a pen from Jo")
    licensed = vn_preps(v.lemma.lower())
    for c in kids:
        if c.deprel in ("obj", "iobj", "nsubj:pass", "obl") or c.deprel.startswith("obl"):
            for g in T.children(c.i):
                if not g.deprel.startswith("nmod") or g.deprel.startswith("nmod:poss"):
                    continue
                p = prep_of(T, g)
                if not p or p == "of" or ("pp:" + p) in out:
                    continue
                ok = (p == "by" and passive) or p in licensed or (p == "for" and is_money(T, g.i)) or \
                     (p in ("to",) and is_animate(T, g.i) and c.deprel in ("obj", "nsubj:pass")) or \
                     (p in ("on", "in", "at", "during") and (g.lemma.lower() in TIME_WORDS))
                if ok:
                    if p == "by" and passive:
                        out["subj"] = g.i
                    else:
                        out["pp:" + p] = g.i
    if "pass_subj" in out:
        ps = out.pop("pass_subj")
        if "obj" in out and "iobj" not in out:
            out["iobj"] = ps          # "Kim was given 3 apples"
        elif "obj" not in out:
            out["obj"] = ps
    return out, passive


def fill_missing(T, v, sl, passive):
    """Subjects/objects shared through relative clauses, participles, control and coordination."""
    # relative clause: relative pronoun stands for the modified noun
    if v.deprel.startswith("acl"):
        noun = v.head
        rel = None
        for k, i in sl.items():
            if T[i].form.lower() in ("who", "whom", "which", "that") and T[i].upos in ("PRON", "DET", "SCONJ"):
                rel = k
        if rel:
            sl[rel] = noun
        elif v.deprel == "acl:relcl":
            if "obj" not in sl and not passive:
                sl["obj"] = noun
            elif "subj" not in sl and not passive:
                sl["subj"] = noun
            elif passive and "obj" not in sl:
                sl["obj"] = noun
        else:   # participle: "the apples given to Kim" / "the man giving apples"
            if passive or v.xpos == "VBN":
                if "obj" not in sl:
                    sl["obj"] = noun
            elif "subj" not in sl:
                sl["subj"] = noun
    if "subj" not in sl:
        h = T[v.head] if v.head else None
        if h is not None and v.deprel in ("xcomp",):
            # object control ("asked Kim to go") else subject control
            o = T.child(h.i, "obj")
            s2, _ = slots(T, h)
            sl["subj"] = o.i if o is not None and h.lemma not in ("promise",) else s2.get("subj", sl.get("subj"))
            if sl.get("subj") is None:
                sl.pop("subj", None)
        elif h is not None and v.deprel in ("conj",) and h.upos in ("VERB", "AUX"):
            s2, p2 = slots(T, h)
            fill_missing(T, h, s2, p2)
            if "subj" in s2 and not passive:
                sl["subj"] = s2["subj"]
            elif "obj" in s2 and passive and "obj" not in sl:
                sl["obj"] = s2["obj"]
        elif h is not None and v.deprel.startswith("advcl") and v.xpos in ("VBG", "VB", "VBN"):
            s2, _ = slots(T, h)
            if "subj" in s2 and not passive:
                sl["subj"] = s2["subj"]
    return sl


# ---------------------------------------------------------------- role assignment
def vn_roles(lemma, sl, T):
    """Best VerbNet (class, frame) for the observed slots. Returns ({slot: role}, class id)."""
    cands = vn.classes_of(lemma)
    best = (-1e9, None, {})
    have = set(k for k in sl if k in ("subj", "obj", "iobj") or k.startswith("pp:"))
    for rank, (cid, srank, cnt) in enumerate(cands[:8]):
        c = vn.cls(cid)
        for fr in c["frames"]:
            fs = {}
            for s, role in fr["slots"]:
                fs.setdefault(s, role)
                if s.startswith("pp:") and s not in fs:
                    fs[s] = role
            m = {k: fs[k] for k in have if k in fs}
            miss_frame = len({s for s, _ in fr["slots"] if not s.startswith("pp:")} - have)
            sc = 2.0 * len(m) - 0.7 * miss_frame - 0.6 * rank - 0.02 * (srank if srank < 99 else 20)
            for k, role in m.items():
                if role in c.get("animate", []) and k in sl and not is_animate(T, sl[k]):
                    sc -= 1.0
                if role in ("Asset", "Extent", "Value") and k in sl and not (is_money(T, sl[k]) or is_measure(T, sl[k]) or T[sl[k]].upos == "NUM"):
                    sc -= 3.0
            if sc > best[0]:
                best = (sc, cid, m)
    return best[2], best[1]


def generic_role(slot, T, i, lemma):
    w = T[i]
    low = w.lemma.lower()
    cats = noun_cats(w) if w.upos in ("NOUN", "PROPN") else set()
    if slot == "subj":
        return "agent"
    if slot == "obj":
        return "theme"
    if slot == "iobj":
        return "recipient"
    if slot == "tmod":
        return "time"
    if slot == "advloc":
        return "location"
    if slot == "npadj":
        if low in TIME_WORDS or cats & {"time", "day", "timeunit"}:
            return "time"
        return "amount"
    if not slot.startswith("pp:"):
        return None
    p = slot[3:]
    timey = low in TIME_WORDS or bool(cats & {"time", "day", "timeunit", "event"}) or (w.upos == "NUM" and re.fullmatch(r"1\d{3}|20\d\d", w.form))
    if p in ("on", "in", "at", "during", "before", "after", "since", "until", "till", "by") and timey:
        return "time"
    if p in ("to", "toward", "towards", "for") and is_animate(T, i):
        return "recipient" if p != "for" else "beneficiary"
    if p in ("to", "into", "onto", "toward", "towards", "up to"):
        return "goal"
    if p in ("from", "out of", "off", "off of"):
        return "source"
    if p == "with":
        if cats & {"artifact", "instrumentality", "body"} and not is_animate(T, i):
            return "instrument"
        return "co-agent" if is_animate(T, i) else None
    if p in ("using", "via"):
        return "instrument"
    if p in ("for",) and (low in MONEY_WORDS or w.form.startswith("$") or any(c.form in ("$", "£", "€") for c in T.children(i))):
        return "amount"
    if p in ("about", "regarding", "concerning", "on") and not (cats & {"location", "structure", "artifact"}):
        return "theme" if p != "on" else "location"
    if p in ("in", "on", "at", "inside", "under", "near", "behind", "beside", "outside", "over", "above", "below",
             "across", "around", "between", "among", "next to", "in front of", "within"):
        return "location"
    if p in ("through", "along", "past", "via"):
        return "location"
    return None


def is_money(T, i):
    w = T[i]
    if w.form.startswith("$") or w.lemma.lower() in MONEY_WORDS:
        return True
    return any(c.form in ("$", "£", "€", "¥") or c.lemma.lower() in MONEY_WORDS for c in T.children(i)
               if c.deprel in ("nmod", "compound", "nmod:npmod", "dep", "amod", "nummod", "det"))


def is_measure(T, i):
    w = T[i]
    return w.lemma.lower() in MEASURE_WORDS and any(c.deprel == "nummod" for c in T.children(i))


_VP = {}


def vn_preps(lemma):
    """Prepositions that VerbNet frames of the verb's top classes take as arguments."""
    if lemma not in _VP:
        ps = set()
        for cid, _, _ in vn.classes_of(lemma)[:3]:
            for fr in vn.cls(cid)["frames"]:
                for sl, role in fr["slots"]:
                    if sl.startswith("pp:") and role not in ("Location", "Time", "Trajectory"):
                        ps.add(sl[3:])
        _VP[lemma] = ps
    return _VP[lemma]


def verb_lemma(T, v):
    prt = [c.form.lower() for c in T.children(v.i, "compound:prt")]
    lem = v.lemma.lower()
    return (lem + " " + prt[0]) if prt else lem, lem


def event_name(lemma, base):
    for l in (lemma, base):
        if l in EVENT_OVERRIDE:
            return EVENT_OVERRIDE[l]
    ln = wn.lexname(base, "v")
    return LEX_EVENT.get(ln, base)


def make_frame(T, v, antecedents, lemma_override=None, extra_slots=None, exclude=()):
    sl, passive = slots(T, v)
    sl = fill_missing(T, v, sl, passive)
    sl = {k: i for k, i in sl.items() if i not in exclude}
    if extra_slots:
        for k, i in extra_slots.items():
            sl.setdefault(k, i)
    lemma, base = verb_lemma(T, v)
    if lemma_override:
        lemma, base = lemma_override, lemma_override.split()[0]
    mapping, cid = vn_roles(lemma, sl, T)
    if cid is None and lemma != base:
        mapping, cid = vn_roles(base, sl, T)
    roles = {}
    for k, i in sl.items():
        r = VNROLE.get(mapping.get(k), None) if k in mapping else None
        if k in mapping and mapping.get(k) not in VNROLE:
            r = generic_role(k, T, i, base)
        if r is None:
            r = generic_role(k, T, i, base)
        if r is None or r in ("co-agent", "attribute"):
            continue
        # time and location adjuncts are recognised by their filler whatever VerbNet says
        if k.startswith("pp:") or k in ("tmod", "npadj"):
            g = generic_role(k, T, i, base)
            if g in ("time",):
                r = g
        roles.setdefault(r, (k, i))
    # canonical layer ------------------------------------------------------------
    ev = event_name(lemma, base)
    fill = {r: mention(T, i, antecedents) for r, (k, i) in roles.items()}
    slot_of = {r: k for r, (k, i) in roles.items()}
    idx_of = {r: i for r, (k, i) in roles.items()}
    # money is an amount; a measured quantity (3 miles) is an amount
    for r in ("theme", "location", "goal", "source", "attribute"):
        if r in fill and "amount" not in fill and (is_money(T, idx_of[r]) or is_measure(T, idx_of[r])) and r != "source":
            fill["amount"] = fill.pop(r)
    # "it costs Kim $5": cost(theme=pen, iobj=buyer)
    if base == "cost":
        f2 = {}
        for r, f in fill.items():
            k = slot_of.get(r)
            if k == "subj":
                f2["theme"] = f
            elif k == "iobj" or (k == "obj" and not (is_money(T, idx_of[r])) and "iobj" not in slot_of.values()):
                f2["agent"] = f
            elif r == "amount" or k == "obj":
                f2["amount"] = f
            else:
                f2[r] = f
        fill = f2
    # buy/spend/pay: "for $5" is the amount; "spend $5 on X": X is the theme
    if base in ("spend", "pay", "waste", "invest") and "pp:on" in slot_of.values():
        for r, k in list(slot_of.items()):
            if k == "pp:on" and r in fill:
                fill["theme"] = fill.pop(r)
    if base in ("pay",) and "pp:for" in slot_of.values():
        for r, k in list(slot_of.items()):
            if k == "pp:for" and r in fill and not is_money(T, idx_of[r]):
                fill["theme"] = fill.pop(r)
    # converse verbs: a named giver becomes the agent, the receiver the recipient
    if base in SWAP_ONLY_IF_GIVER or lemma in ("take from",):
        src = None
        for r in ("source", "agent_from"):
            if r in fill:
                src = r
        if src and fill_is_animate(T, fill[src]) and "agent" in fill:
            fill["recipient"] = fill.pop("agent")
            fill["agent"] = fill.pop(src)
    if base == "lose" and "recipient" in fill and fill_is_animate(T, fill["recipient"]) and ev == "lose":
        # "Kim lost to Jo" = Jo beat Kim
        fill["theme"] = fill.pop("agent") if "agent" in fill else None
        fill["agent"] = fill.pop("recipient")
        ev = "compete"
        if fill["theme"] is None:
            del fill["theme"]
    # placement verbs: the in/on phrase is the goal
    if base in PLACEMENT or ev == "put":
        if "location" in fill and "goal" not in fill:
            fill["goal"] = fill.pop("location")
        if base == "fill" and "pp:with" in slot_of.values():
            # fill X with Y == pour Y into X
            for r, k in list(slot_of.items()):
                if k == "pp:with" and r in fill:
                    y = fill.pop(r)
                    if "theme" in fill:
                        fill["goal"] = fill.pop("theme")
                    fill["theme"] = y
    if ev == "move" and "agent" not in fill and slot_of.get("theme") == "subj" and not passive:
        fill["agent"] = fill.pop("theme")
    if ev == "move":
        for r, k in list(slot_of.items()):
            if r in fill and k in ("pp:to", "pp:into", "pp:toward", "pp:towards", "pp:onto") and r in ("location",):
                fill["goal"] = fill.pop(r)
    if ev in ("transfer", "communicate", "throw") and "goal" in fill and "recipient" not in fill and fill_is_animate(T, fill["goal"]):
        fill["recipient"] = fill.pop("goal")
    # amounts as numbers
    if "amount" in fill:
        a = fill["amount"]
        if a.get("num") is not None:
            a = dict(a); a["head"] = str(a["num"])
            fill["amount"] = a
    neg = any(c.form.lower() in NEG_WORDS and c.deprel in ("advmod", "det", "neg") for c in T.children(v.i))
    numbers = {}
    for r, f in fill.items():
        if f and f.get("num") is not None and r != "amount":
            numbers[f["head"].lower() if f.get("upos") != "PROPN" else f["head"]] = f["num"]
    return {"event": ev, "pred": lemma, "vn": cid, "roles": {r: f for r, f in fill.items() if f},
            "numbers": numbers, "neg": neg, "voice": "passive" if passive else "active",
            "sent": v.sent, "i": v.i}


def fill_is_animate(T, f):
    if f is None:
        return False
    if f.get("pron") in PERSON_PRON or f.get("upos") == "PROPN":
        return True
    i, s = f.get("i"), f.get("sent")
    if s == T.w[0].sent and i:
        return is_animate(T, i)
    h = f.get("head", "")
    return h[:1].isupper() or bool(wn.categories(h.lower()) & {"person", "organization"})


def predicates(T):
    """Tokens that head an event: verbs (not auxiliaries), plus light-verb nominals."""
    out = []
    for w in T.w:
        if w.upos == "VERB" or (w.upos == "AUX" and w.deprel in ("root", "conj", "ccomp", "advcl", "xcomp") and w.lemma != "be"):
            out.append(w)
    return out


def frames_from_trees(trees):
    ants = coref(trees)
    out = []
    for T in trees:
        covered = set()
        res = []
        for v in predicates(T):
            fr = light_verb_frame(T, v, ants) or use_frame(T, v, ants)
            if fr is None:
                fr = make_frame(T, v, ants)
            covered.update(fr.get("covers", []))
            res.append((v.i, fr))
        out.extend(fr for i, fr in res if i not in covered or fr.get("via"))
    return out


def light_verb_frame(T, v, ants):
    """'made a payment of $5 to Kim' -> pay; 'gave Kim a call' -> call."""
    if v.lemma.lower() not in LIGHT_VERBS:
        return None
    o = T.child(v.i, "obj")
    if o is None or o.upos != "NOUN":
        return None
    verbs = nominal_verbs(o.lemma.lower())
    if not verbs:
        return None
    vb = verbs[0]
    extra = {}
    for c in T.children(o.i):
        if c.deprel.startswith("nmod"):
            p = prep_of(T, c)
            if p == "of":
                extra["obj"] = c.i
            elif p:
                extra["pp:" + p] = c.i
    sl, passive = slots(T, v)
    fr = make_frame(T, v, ants, lemma_override=vb, extra_slots=extra, exclude=(o.i,))
    fr["light"] = v.lemma.lower()
    return fr


def use_frame(T, v, ants):
    """'used a knife to cut the rope' -> cut(instrument=knife)."""
    if v.lemma.lower() not in ("use", "employ"):
        return None
    o = T.child(v.i, "obj")
    x = [c for c in T.children(v.i) if c.deprel in ("xcomp", "advcl") and c.upos == "VERB"]
    if o is None or not x:
        return None
    fr = make_frame(T, x[0], ants, extra_slots={"pp:with": o.i})
    fr["covers"] = [x[0].i]
    s, _ = slots(T, v)
    if "subj" in s and "agent" not in fr["roles"]:
        fr["roles"]["agent"] = mention(T, s["subj"], ants)
    inst = mention(T, o.i, ants)
    fr["roles"]["instrument"] = inst
    for r in list(fr["roles"]):
        if r != "instrument" and fr["roles"][r].get("i") == o.i and fr["roles"][r].get("sent") == o.sent:
            del fr["roles"][r]
    fr["via"] = "use"
    return fr


_NOMV = {}


def nominal_verbs(noun):
    """Verbs derived from a noun (payment -> pay), by suffix rules checked against WordNet."""
    if noun in _NOMV:
        return _NOMV[noun]
    cands = []
    rules = [("ment", ""), ("ation", "e"), ("ation", ""), ("ition", "e"), ("tion", "e"), ("sion", "d"),
             ("sion", "de"), ("al", ""), ("ance", ""), ("ence", ""), ("ing", ""), ("ery", ""), ("y", "")]
    special = {"gift": "give", "sale": "sell", "purchase": "purchase", "loan": "lend", "donation": "donate",
               "delivery": "deliver", "call": "call", "visit": "visit", "trip": "travel", "journey": "travel",
               "walk": "walk", "ride": "ride", "drive": "drive", "bath": "bathe", "promise": "promise",
               "offer": "offer", "decision": "decide", "choice": "choose", "speech": "speak", "talk": "talk",
               "look": "look", "kick": "kick", "push": "push", "hug": "hug", "kiss": "kiss", "bite": "bite",
               "repair": "repair", "refund": "refund", "deposit": "deposit", "withdrawal": "withdraw",
               "presentation": "present", "explanation": "explain", "complaint": "complain",
               "apology": "apologise", "request": "request", "reply": "reply", "answer": "answer",
               "phone call": "call", "shower": "shower", "nap": "nap", "run": "run", "swim": "swim",
               "jog": "jog", "hike": "hike", "bet": "bet", "order": "order", "tip": "tip", "transfer": "transfer",
               "contribution": "contribute", "payment": "pay", "sale": "sell", "lesson": "teach",
               "description": "describe", "suggestion": "suggest", "warning": "warn", "reminder": "remind"}
    if noun in special:
        cands.append(special[noun])
    else:
        for suf, rep in rules:
            if noun.endswith(suf) and len(noun) > len(suf) + 2:
                b = noun[: -len(suf)] + rep
                if wn.has(b, "v"):
                    cands.append(b)
                    break
    _NOMV[noun] = cands
    return cands


# ---------------------------------------------------------------- main frame
SKIP_MAIN = {"be", "have", "seem", "appear", "want", "decide", "try", "manage", "begin", "start", "continue",
             "need", "like", "love", "plan", "hope", "use", "happen", "turn", "end", "finish", "go", "get",
             "let", "help", "make", "come"}


def main_frame(frames, trees):
    """The frame for the main event of the last sentence."""
    if not frames:
        return None
    last = trees[-1].w[0].sent
    fs = [f for f in frames if f["sent"] == last] or frames
    T = trees[-1]
    root = [w for w in T.w if w.deprel == "root"]
    by_i = {f["i"]: f for f in fs}
    if root:
        r = root[0]
        cur = r
        for _ in range(4):
            # cleft "It was Jo who gave...": follow the relative clause
            if cur.i not in by_i or cur.lemma.lower() in ("be",):
                rc = [c for c in T.children(cur.i) if c.deprel in ("acl:relcl", "advcl", "ccomp", "csubj", "xcomp")]
                nsub = T.children(cur.i)
                if not rc:
                    for c in nsub:
                        rc = [g for g in T.children(c.i) if g.deprel == "acl:relcl"]
                        if rc:
                            break
                if rc:
                    cur = rc[0]
                    continue
            f = by_i.get(cur.i)
            if f and f.get("light"):
                return f
            if f and cur.lemma.lower() in SKIP_MAIN:
                x = [c for c in T.children(cur.i) if c.deprel in ("xcomp",) and c.i in by_i]
                if x and not f.get("via"):
                    cur = x[0]
                    continue
            if f:
                return f
            break
    return fs[0]


def signature(fr, with_event=True):
    """Hashable normal form of a frame for invariance checks."""
    if fr is None:
        return None
    roles = tuple(sorted((r, (f.get("head") or "").lower()) for r, f in fr["roles"].items()
                         if r in ("agent", "theme", "recipient", "beneficiary", "source", "goal", "instrument",
                                  "location", "time", "amount")))
    nums = tuple(sorted((k.lower(), float(v)) for k, v in fr["numbers"].items()))
    return ((fr["event"] if with_event else ""), roles, nums, fr["neg"])
