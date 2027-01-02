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
import os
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
TITLES = {"dr", "mr", "mrs", "ms", "miss", "prof", "professor", "captain", "capt", "admiral", "chef", "inspector",
          "officer", "sir", "madam", "lady", "lord", "uncle", "aunt", "grandma", "grandpa", "coach", "judge", "doctor",
          "nurse", "sergeant", "sgt", "detective", "father", "sister", "brother", "king", "queen", "prince", "princess",
          "president", "senator", "governor", "mayor", "general", "colonel", "lieutenant", "agent", "principal"}
PERSON_PRON = {"i", "you", "he", "she", "we", "they", "me", "him", "her", "us", "them", "who", "whom",
               "myself", "yourself", "himself", "herself", "ourselves", "themselves", "someone", "somebody",
               "everyone", "everybody", "anyone", "nobody"}
TIME_WORDS = {"yesterday", "today", "tomorrow", "tonight", "now", "later", "earlier", "recently", "soon",
              "morning", "afternoon", "evening", "night", "weekend", "week", "month", "year", "day", "hour",
              "minute", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
              "january", "february", "march", "april", "may", "june", "july", "august", "september",
              "october", "november", "december", "christmas", "easter", "summer", "winter", "spring",
              "autumn", "fall", "noon", "midnight", "dawn", "dusk", "birthday", "holiday", "lunchtime",
              "semester", "season", "decade", "century", "date", "time", "o'clock", "pm", "am", "p.m.", "a.m.",
              "sunrise", "sunset", "bedtime", "weekday", "quarter", "term", "vacation", "break", "recess"}
EVENT_NOUNS = {"lunch", "breakfast", "dinner", "party", "meeting", "game", "class", "school", "match", "show",
               "concert", "race", "storm", "war", "wedding", "funeral", "trip", "flight", "practice", "lesson",
               "exam", "test", "festival", "ceremony", "service", "movie", "film", "talk", "lecture", "shift",
               "work", "church", "event", "visit", "dance", "meal", "recital", "season", "tournament"}
MONEY_WORDS = {"dollar", "cent", "penny", "euro", "yen", "buck", "money", "cash", "quarter", "dime",
               "nickel", "rupee", "peso", "franc", "$", "£", "€", "¥"}
MEASURE_WORDS = {"centimetre", "centimeter", "millimetre", "millilitre", "kilo", "mile", "kilometer", "kilometre", "km", "meter", "metre", "foot", "feet", "inch", "yard",
                 "pound", "ounce", "gram", "kilogram", "kg", "lb", "ton", "tonne", "liter", "litre", "gallon",
                 "quart", "pint", "hour", "minute", "second", "day", "week", "month", "year", "degree",
                 "percent", "%", "acre", "calorie", "mph", "km/h"}
LIGHT_VERBS = {"make", "give", "take", "have", "do", "get", "pay", "offer", "carry", "conduct", "perform", "place", "put"}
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
CONVERSE_RECEIVE = {"catch", "receive", "get", "obtain", "borrow", "accept", "collect", "inherit", "win", "take",
                    "buy", "purchase", "acquire", "gain", "rent", "hire", "learn", "hear", "steal"}
# among those, the ones where the giver acts (so swap); take/steal keep the taker as agent
SWAP_ONLY_IF_GIVER = {"catch", "receive", "get", "obtain", "borrow", "accept", "collect", "inherit", "buy", "purchase",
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


def num_value(w, T=None):
    v = _num_value(w)
    if v is not None and T is not None:
        # "two and a half"
        if any(c.form.lower() == "half" and c.deprel in ("conj", "nmod", "nummod", "compound") and c.i > w.i for c in T.children(w.i)) or (
                w.i + 3 <= len(T.w) and T[w.i + 1].form.lower() == "and" and T[w.i + 3].form.lower() == "half"):
            v = v + 0.5
        for c in T.children(w.i):
            if c.deprel == "conj" and c.form.lower() in ("dozen", "hundred", "thousand", "million") and c.i == w.i + 1:
                v = v * (_num_value(c) or 1)
            if c.deprel in ("nummod", "compound") and c.i < w.i:
                m = _num_value(c)
                if m is not None:
                    v = v * m if v >= 10 and (v in (12, 100, 1000, 1000000) or c.form.lower() not in NUMWORDS) else v
    return v


def _num_value(w):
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
    from .quantity import FRAC_WORDS, number as qnumber
    w = T[i]
    num = None
    head = i
    prop = None
    lw = w.form.lower()
    # "20% of them", "half of his money", "a quarter of the 20 apples", "two thirds of the cake"
    if lw.endswith("%") or lw in ("percent",) or lw in FRAC_WORDS or re.fullmatch(r"\d+/\d+", lw):
        of = [c for c in T.children(i) if c.deprel.startswith("nmod") and any(
            g.form.lower() == "of" for g in T.children(c.i, "case"))]
        if of:
            if lw.endswith("%"):
                v = qnumber(w); prop = v / 100 if v is not None else None
            elif lw == "percent":
                nn = [qnumber(c) for c in T.children(i) if c.deprel == "nummod" and qnumber(c) is not None]
                prop = nn[0] / 100 if nn else None
            elif lw in FRAC_WORDS:
                prop = FRAC_WORDS[lw]
                nn = [qnumber(c) for c in T.children(i) if c.deprel in ("nummod", "det") and qnumber(c) is not None]
                if nn:
                    prop = prop * nn[0]
            else:
                prop = qnumber(w)
            i = head = of[0].i
            w = T[i]
    elif w.head and lw not in FRAC_WORDS:
        pass
    if prop is None:
        # "half the apples", "half his money"
        for c in T.children(i):
            if c.form.lower() in FRAC_WORDS and c.deprel in ("det:predet", "det", "amod", "nummod", "nmod:npmod", "compound") and c.i < i:
                prop = FRAC_WORDS[c.form.lower()]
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
            if c.deprel in ("nummod", "nummod:gov"):
                v = num_value(c, T)
                if v is not None:
                    num = v if num is None else num * v   # "two dozen"
            elif c.form.lower() in QUANT_NOUNS and c.deprel in ("nmod", "nmod:npmod", "compound", "amod", "det", "nmod:unmarked"):
                num = num_value(c, T) or QUANT_NOUNS[c.form.lower()]
        # "a dozen eggs" parsed with dozen as head
        if hw.form.lower() in QUANT_NOUNS and hw.upos != "NUM":
            of = [c for c in T.children(head) if c.deprel.startswith("nmod")]
            if of:
                num = QUANT_NOUNS[hw.form.lower()] * (num or 1)
                head = of[0].i
                hw = T[head]
    if hw.upos == "NUM" and num is None:
        num = num_value(hw)
    drop = set()
    for c in T.children(head):
        if c.deprel in ("case", "punct", "acl:relcl", "acl") or (c.deprel.startswith("nmod") and not c.deprel.startswith("nmod:poss")
                                                                and not any(g.form.lower() == "of" for g in T.children(c.i, "case"))):
            drop |= set(T.subtree(c.i))
    text = " ".join(T[k].form for k in T.subtree(head) if k not in drop)
    # copular identity: "the person who gave ... was Jo", "Kim was the one who ..."
    if hw.upos in ("NOUN", "PRON") and hw.deprel in ("nsubj",) and hw.head and T.child(hw.head, "cop") is not None \
            and T[hw.head].upos == "PROPN":
        head, hw = hw.head, T[hw.head]
    elif hw.upos in ("NOUN", "PRON") and T.child(head, "cop") is not None:
        sj = T.child(head, "nsubj")
        if sj is not None and sj.upos == "PROPN":
            head, hw = sj.i, sj
    # titles: "Dr. Lopez", "Chef Marco", "Captain Reyes" -> the name
    if hw.form.lower().rstrip(".") in TITLES:
        nm = [c for c in T.children(head) if c.deprel in ("flat", "compound", "appos", "flat:name") and c.upos == "PROPN"]
        if nm:
            head, hw = nm[-1].i if nm[-1].i > head else nm[0].i, T[nm[-1].i if nm[-1].i > head else nm[0].i]
    elif hw.upos == "PROPN":
        tt = [c for c in T.children(head) if c.deprel == "compound" and c.form.lower().rstrip(".") in TITLES]
        # "Dr. Lopez" parsed with the title as a compound of the name: head is already the name
    # "the word banana", "the name Olga": the apposed item is what is meant
    if hw.upos == "NOUN" and hw.lemma.lower() in ("word", "name", "term", "phrase", "letter", "number", "string", "sentence"):
        ap = [c for c in T.children(head) if c.deprel in ("appos", "compound", "flat", "dep") and c.i > head]
        if ap:
            head, hw = ap[0].i, ap[0]
    # "her friend, Nelly," -> the name
    if hw.upos == "NOUN":
        ap = [c for c in T.children(head) if c.deprel == "appos" and c.upos == "PROPN"]
        if ap:
            head, hw = ap[0].i, ap[0]
    ref = None
    low = hw.form.lower()
    if hw.upos == "PRON" and antecedents is not None:
        ref = antecedents.get((hw.sent, head))
    if ref is not None:
        r = dict(ref)
        r["num"] = num if num is not None else None
        r["text"] = text
        r["pron"] = low
        if prop is not None:
            r["proportion"] = float(prop)
        return r
    if hw.upos == "PROPN":
        hd = hw.form
    elif hw.upos == "NUM":
        hd = str(num_value(hw)) if num_value(hw) is not None else low
    else:
        hd = hw.lemma.lower()
        if low in ("$", "£", "€"):
            hd = "dollar" if low == "$" else ("pound" if low == "£" else "euro")
    wh = low in ("who", "whom", "what", "which", "whose", "where", "when") or (
        low in ("much", "many") and any(g.form.lower() == "how" for g in T.children(head))) or any(
        c.form.lower() in ("which", "what", "whose") and c.deprel == "det" for c in T.children(head)) or any(
        c.form.lower() == "many" or c.form.lower() == "much" for c in T.children(head)
        if any(g.form.lower() == "how" for g in T.children(c.i)))
    out = {"head": hd, "text": text, "i": head, "sent": hw.sent, "num": num, "upos": hw.upos}
    if prop is not None:
        out["proportion"] = float(prop)
        poss = [c for c in T.children(head) if c.deprel.startswith("nmod:poss")]
        if poss:
            pr = poss[0]
            if pr.upos == "PRON" and antecedents is not None and (pr.sent, pr.i) in antecedents:
                out["owner"] = antecedents[(pr.sent, pr.i)].get("head")
            else:
                out["owner"] = pr.form if pr.upos == "PROPN" else pr.lemma.lower()
    from .quantity import unit_of, unit_kind
    if num is not None or hw.upos in ("NOUN", "SYM"):
        u = unit_of(T, head) if hw.upos != "NUM" else None
        if hw.upos == "NUM" and hw.head and T[hw.head].form in ("$",):
            u = "dollar"
        if u:
            out["unit"] = "dollar" if u == "$" else u
            out["kind"] = unit_kind(out["unit"])
    if any(c.form.lower() in ("each", "every") and c.deprel == "det" for c in T.children(head)):
        out["each"] = True
    if wh:
        out["wh"] = True
    return out


def _gov_verb(T, i):
    k = T[i].head
    for _ in range(6):
        if k == 0:
            return None
        if T[k].upos in ("VERB", "AUX"):
            return k
        k = T[k].head
    return None


def coref(trees):
    """Pronoun -> antecedent filler. Uses the learned mention-ranking model (corefmodel.py, trained
    on GUM) when the model set has one, following the chain back to its first named or nominal
    mention; otherwise the rules below."""
    from . import corefmodel
    try:
        ante = corefmodel.antecedents(trees)
    except Exception:
        ante = None
    if ante is None:
        return coref_rules(trees)
    tree_of = {T.w[0].sent: T for T in trees}
    out = {}
    for T in trees:
        for w in T.w:
            if w.upos != "PRON" or w.form.lower() not in ("he", "him", "his", "she", "her", "hers", "it", "its", "they", "them",
                                                          "their", "himself", "herself", "itself", "themselves"):
                continue
            key = (w.sent, w.i)
            seen = 0
            rep = None
            while key in ante and seen < 50:
                key = ante[key]; seen += 1
                Tk = tree_of.get(key[0])
                if Tk is not None and Tk[key[1]].upos != "PRON":
                    rep = key
                    if Tk[key[1]].upos == "PROPN":
                        break
            if rep is not None:
                out[(w.sent, w.i)] = mention(tree_of[rep[0]], rep[1])
    return out


def coref_rules(trees):
    """Map (sent, i) of personal pronouns to the filler of their antecedent: the most recent
    compatible mention, preferring a subject for subject pronouns; a plain object pronoun never
    takes the subject of its own verb, a reflexive always does."""
    out = {}
    seen = []   # (sent, i, filler, animate, plural, is_subject)
    PRONS = ("he", "him", "his", "she", "her", "hers", "it", "its", "they", "them", "their", "himself", "herself",
             "itself", "themselves")
    for T in trees:
        for w in T.w:
            low = w.form.lower()
            if w.upos == "PRON" and low in PRONS:
                want_anim = low not in ("it", "its", "itself")
                want_plural = low in ("they", "them", "their", "themselves")
                refl = low.endswith("self") or low.endswith("selves")
                gv = _gov_verb(T, w.i)
                own_subj = None
                if gv:
                    sj = [c for c in T.children(gv) if c.deprel in ("nsubj", "nsubj:pass")]
                    own_subj = sj[0].i if sj else None
                cands = []
                for s, i, f, anim, pl, subj, rel in reversed(seen):
                    if s == w.sent and i == w.i:
                        continue
                    if want_anim and not want_plural and not anim:
                        continue
                    if not want_anim and anim:
                        continue
                    if want_plural and not pl:
                        continue
                    if not want_plural and pl and not anim:
                        continue
                    if s == w.sent and own_subj == i and not refl and w.deprel not in ("nsubj", "nsubj:pass") \
                            and not w.deprel.startswith("nmod:poss"):
                        continue
                    cands.append((s, i, f, subj, rel))
                if refl and own_subj:
                    cands = [c for c in cands if c[0] == w.sent and c[1] == own_subj] or cands
                if not cands:
                    continue
                pick = cands[0]
                if low in ("it", "them", "its", "itself", "themselves") and not want_anim or (low in ("them",) and pick[2].get("upos") != "PROPN"):
                    # an inanimate pronoun prefers an antecedent that was a core argument, not a place
                    core = [c for c in cands if c[4] in ("obj", "nsubj", "nsubj:pass", "iobj", "root", "conj", "appos")]
                    if core and core[0] is not pick and (pick[4].startswith("obl") or pick[4].startswith("nmod")):
                        pick = core[0]
                if w.deprel in ("nsubj", "nsubj:pass"):
                    prev = [c for c in cands if c[3] and c[0] < w.sent]
                    same = [c for c in cands if c[0] == w.sent]
                    if prev and not same:
                        pick = prev[0]
                out[(w.sent, w.i)] = pick[2]
                continue
            if w.upos in ("PROPN", "NOUN") and w.deprel not in ("compound", "flat"):
                f = mention(T, w.i)
                seen.append((w.sent, w.i, f, is_animate(T, w.i), w.xpos in ("NNS", "NNPS"),
                             w.deprel in ("nsubj", "nsubj:pass"), w.deprel))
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
    # do-support questions: "Who did Daniel give the ball to?", "How many apples did Jo give Kim?"
    subs = [c for c in kids if c.deprel in ("nsubj", "nsubj:pass")]
    fronted = None
    if len(subs) >= 2 and any(c.deprel in ("aux", "aux:pass") and c.lemma.lower() in ("do", "be", "have", "will", "can", "would", "should")
                              and subs[0].i < c.i < subs[1].i for c in kids):
        fronted = subs[0]
        kids = [c for c in kids if c.i != fronted.i]
    WHW = ("who", "whom", "what", "which")
    dangling = [c for c in kids if c.deprel == "case" and c.i > v.i]
    if fronted is None and dangling:
        # "Who was the book written by?", "What did Sam cut the rope with?": a fronted wh-word and a stranded preposition
        whs = [c for c in kids if c.i < v.i and (c.form.lower() in WHW or any(d.form.lower() in ("which", "what", "whose") for d in T.children(c.i)))
               and c.deprel in ("nsubj", "nsubj:pass", "obj", "obl", "iobj", "dep")]
        others = [c for c in kids if c.deprel in ("nsubj", "nsubj:pass") and c not in whs]
        if whs and (others or whs[0].deprel in ("obj", "obl", "dep", "iobj")):
            fronted = whs[0]
            kids = [c for c in kids if c.i != fronted.i]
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
            elif any(d.form.lower() in ("a", "an", "each", "every", "per") for d in T.children(c.i)) and \
                    c.lemma.lower() in TIME_WORDS:
                out.setdefault("rateper", c.i)          # "$15 an hour", "every week": a rate denominator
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
    # "ate 4 of them" parsed as two siblings: the number and the of-phrase
    for k_, i_ in list(out.items()):
        if T[i_].upos == "NUM" and k_ in ("obj", "npadj"):
            ofs = [c for c in kids if c.i == i_ + 2 and prep_of(T, c) == "of"]
            if ofs:
                # repair the tree: the of-phrase belongs to the number ("4 of them")
                o_ = ofs[0]
                T.kids[o_.head].remove(o_.i); o_.head = i_; o_.deprel = "nmod"; T.kids[i_].append(o_.i)
                out.pop("pp:of", None)
                if k_ == "npadj" and "obj" not in out:
                    out["obj"] = out.pop("npadj")
    # an unmarked nominal that is really the object ("gave 3 of them to Kim" parsed as obl:unmarked)
    if "npadj" in out and "obj" not in out:
        w = T[out["npadj"]]
        if not is_money(T, w.i) and not is_measure(T, w.i) and w.lemma.lower() not in TIME_WORDS and (
                w.upos == "NUM" or any(c.deprel in ("nummod",) for c in T.children(w.i))) and not passive:
            out["obj"] = out.pop("npadj")
    if fronted is not None:
        dangling = [c for c in kids if c.deprel == "case" and c.i > v.i]
        if dangling and dangling[0].form.lower() == "by" and passive:
            out["subj"] = fronted.i
        elif dangling:
            out["pp:" + dangling[0].form.lower()] = fronted.i
        elif "obj" not in out:
            out["obj"] = fronted.i
        else:
            out["npadj"] = fronted.i
    if "obj" not in out:
        np_ = [c for c in kids if c.deprel == "compound:prt" and not c.form.isalpha() and c.upos == "NUM"]
        if np_:
            out["obj"] = np_[0].i          # "gave 5 to Leo" with the number parsed as a particle
    objs = [c for c in kids if c.deprel == "obj"]
    if len(objs) == 1 and "iobj" not in out and vn_takes_iobj(v.lemma.lower()):
        o = objs[0]
        ap = [g for g in T.children(o.i) if g.deprel == "appos" and g.i > o.i and g.upos == "NOUN"]
        cp = [g for g in T.children(o.i) if g.deprel == "compound" and g.upos == "PROPN" and g.i < o.i
              and not any(d.deprel == "det" and d.i < g.i for d in T.children(o.i))]
        if ap and (o.upos == "PROPN" or o.upos == "PRON" or is_animate(T, o.i)):
            out["iobj"], out["obj"] = o.i, ap[0].i         # "sold Eli his bike" parsed as apposition
        elif cp and len(cp) == 1 and cp[0].i == min(x.i for x in T.children(o.i) + [o]):
            out["iobj"] = cp[0].i                          # "taught Mia math" parsed as a compound
    if len(objs) >= 2 and "iobj" not in out:
        out["iobj"], out["obj"] = objs[0].i, objs[1].i     # "sold Kim a pen"
    # PPs the parser hung on an argument noun that the verb licenses ("bought a pen from Jo")
    licensed = vn_preps(v.lemma.lower())
    hosts = list(kids) + [g for c in kids if c.deprel in ("obj", "iobj") for g in T.children(c.i) if g.deprel == "appos"]
    # partitive chains: "half of his money on books" -> the of-noun hosts the verb's PPs too
    hosts += [g for c in kids if c.deprel in ("obj", "nsubj:pass") for g in T.children(c.i)
              if g.deprel.startswith("nmod") and any(x.form.lower() == "of" for x in T.children(g.i, "case"))]
    for c in hosts:
        if c.deprel in ("obj", "iobj", "nsubj:pass", "obl", "appos") or c.deprel.startswith(("obl", "nmod")):
            for g in T.children(c.i):
                if not g.deprel.startswith("nmod") or g.deprel.startswith("nmod:poss"):
                    continue
                p = prep_of(T, g)
                if not p or p == "of" or ("pp:" + p) in out:
                    continue
                ok = (p == "by" and passive) or p in licensed or (p == "for" and is_money(T, g.i)) or \
                     p in ("into", "onto", "toward", "towards") or (c.upos == "PROPN" and p not in ("of",)) or \
                     (p in ("to",) and is_animate(T, g.i) and c.deprel in ("obj", "nsubj:pass")) or \
                     (p in ("on", "in", "at", "during") and (g.lemma.lower() in TIME_WORDS)) or \
                     (p in ("in", "at", "inside", "near", "outside", "behind", "under", "beside", "across", "along", "around")
                      and (noun_cats(g) & {"location", "structure"} or (g.upos == "PROPN" and g.form[:1].isupper()))
                      and not (noun_cats(c) & {"location", "structure"}) and c.upos != "PROPN" or (
                          p in ("in", "on", "at", "during", "before", "after", "until", "since", "by") and _timey(g)))
                if ok:
                    if p == "by" and passive:
                        out["subj"] = g.i
                    else:
                        out["pp:" + p] = g.i
        if c.deprel in ("obj", "iobj", "nsubj:pass", "nsubj") or c.deprel.startswith("obl"):
            for g in T.children(c.i):
                if g.deprel in ("nmod:unmarked", "nmod:tmod", "nmod:npmod", "obl:tmod") and g.lemma.lower() in TIME_WORDS and not any(
                        d.form.lower() in ("a", "an", "each", "every", "per") for d in T.children(g.i)):
                    out.setdefault("tmod", g.i)
                if g.deprel in ("acl", "appos", "dep", "nmod:unmarked", "nmod:npmod") and (is_money(T, g.i) or is_measure(T, g.i)):
                    out.setdefault("money", g.i)
    if "iobj" in out and "obj" not in out and "pass_subj" not in out and not passive:
        out["obj"] = out.pop("iobj")        # a lone "iobj" in an active clause is the object
    if "pass_subj" in out and "iobj" in out and "obj" not in out:
        out["obj"] = out.pop("iobj")        # "were told a story": the retained object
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
                if k == "obj" and k in sl:
                    an = is_animate(T, sl[k])
                    if role in ("Recipient", "Beneficiary", "Experiencer") and not an:
                        sc -= 1.5
                    if role in ("Recipient",) and an:
                        sc += 0.5
            if sc > best[0]:
                best = (sc, cid, m)
    return best[2], best[1]


CONTAINER_NOUNS = {"piece", "cup", "glass", "bag", "box", "bunch", "lot", "pile", "slice", "bottle", "can", "jar",
                   "plate", "bowl", "set", "kind", "type", "sort", "bit", "loaf", "bar", "stack", "handful", "bucket",
                   "basket", "carton", "packet", "pack", "sheet", "roll", "tray", "mug", "pot", "heap", "load", "batch",
                   "portion", "serving", "spoonful", "amount", "quantity", "number", "collection", "crate", "sack",
                   "rest", "remainder", "group", "crowd", "flock", "herd", "pair", "couple", "majority", "most", "all",
                   "top", "bottom", "side", "edge", "end", "middle", "center", "centre", "corner", "front", "back",
                   "part", "area", "section", "half", "bundle", "row", "series", "team", "class", "list", "copy"}
PLACE_PARTS = {"top", "bottom", "side", "edge", "end", "middle", "center", "centre", "corner", "front", "back", "inside",
               "outside", "part", "area", "section", "foot", "base", "rear", "entrance", "shore", "bank", "floor"}
PP_THEME = {("look", "at"), ("stare", "at"), ("glance", "at"), ("gaze", "at"), ("laugh", "at"), ("point", "at"),
            ("listen", "to"), ("search", "for"), ("look", "for"), ("wait", "for"), ("ask", "for"), ("hunt", "for"),
            ("care", "for"), ("reach", "for"), ("shop", "for"), ("vote", "for"), ("apply", "for"), ("work", "on"),
            ("think", "about"), ("talk", "about"), ("write", "about"), ("read", "about"), ("hear", "about"),
            ("dream", "about"), ("know", "about"), ("worry", "about"), ("complain", "about"), ("learn", "about"),
            ("speak", "about"), ("argue", "about"), ("play", "with"), ("deal", "with"), ("rely", "on"),
            ("depend", "on"), ("knock", "on"), ("kick", "at"), ("shoot", "at"), ("aim", "at"), ("fire", "at"),
            ("smile", "at"), ("yell", "at"), ("shout", "at"), ("bark", "at")}
RECIPIENT_OBJ = {"tell", "warn", "show", "offer", "teach", "inform", "notify", "advise", "pay", "tip", "reimburse",
                 "compensate", "refund", "award", "serve", "supply", "provide", "hand", "mail", "email", "text", "message",
                 "bribe", "reward", "brief", "update", "alert", "promise", "owe", "grant", "lend", "loan"}
COMM_ADDRESS = {"call", "phone", "ring", "email", "text", "warn", "remind", "thank", "ask", "tell", "inform",
                "notify", "advise", "teach", "show", "pay", "tip", "phone", "message", "contact", "greet", "answer"}


def _timey(w):
    l = w.lemma.lower()
    if l in TIME_WORDS or l in ("o'clock", "noon", "midnight", "pm", "am", "p.m.", "a.m."):
        return True
    if w.upos == "NUM" and (re.fullmatch(r"1\d{3}|20\d\d", w.form) or re.fullmatch(r"\d{1,2}(:\d\d)?([ap]\.?m\.?)?", w.form.lower())):
        return True
    return bool(wn.categories(l) & {"time", "day", "timeunit"})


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
    if slot == "money":
        return "amount"
    if slot == "advloc":
        return "location"
    if slot == "npadj":
        if low in TIME_WORDS or cats & {"time", "day", "timeunit"}:
            return "time"
        return "amount"
    if not slot.startswith("pp:"):
        return None
    p = slot[3:]
    timey = low in TIME_WORDS or bool(cats & {"time", "day", "timeunit"}) or (w.upos == "NUM" and re.fullmatch(r"1\d{3}|20\d\d", w.form))
    if p in ("during", "before", "after", "since", "until", "till", "throughout") and not is_animate(T, i):
        return "time"
    if p in ("for", "by", "over", "around", "about", "through", "within") and (_timey(w) or low in ("holiday", "holidays", "birthday", "graduation", "wedding", "anniversary", "christmas", "summer", "winter", "vacation", "weekend", "break")):
        return "time"
    if p in ("on", "in", "at", "by", "over", "within", "around") and timey:
        return "time"
    if p in ("to", "toward", "towards", "for") and is_animate(T, i):
        return "recipient" if p != "for" else "beneficiary"
    if p in ("to", "into", "onto", "toward", "towards", "up to"):
        return "goal"
    if p in ("from", "out of", "off", "off of"):
        return "source"
    if p == "with":
        if not is_animate(T, i) and w.upos in ("NOUN", "PROPN") and not (cats & {"person", "organization", "group"}):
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
    if w.lemma.lower() in ("quarter", "quarters") and (any(c.deprel.startswith("nmod") for c in T.children(i)) or
                                                       any(c.form.lower() in ("a", "one", "three") for c in T.children(i))):
        return False                     # "a quarter of them" is a fraction, not a coin
    if w.form.startswith("$") or w.lemma.lower() in MONEY_WORDS:
        return True
    return any(c.form in ("$", "£", "€", "¥") or c.lemma.lower() in MONEY_WORDS for c in T.children(i)
               if c.deprel in ("compound", "nmod:npmod", "dep", "amod", "nummod", "det"))


def is_measure(T, i):
    w = T[i]
    return w.lemma.lower() in MEASURE_WORDS and any(c.deprel == "nummod" for c in T.children(i))


_VP = {}
_VI = {}


def vn_takes_iobj(lemma):
    if lemma not in _VI:
        _VI[lemma] = any(sl == "iobj" for cid, _, _ in vn.classes_of(lemma)[:3]
                         for fr in vn.cls(cid)["frames"] for sl, _ in fr["slots"])
    return _VI[lemma]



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
    prt = [c.form.lower() for c in T.children(v.i, "compound:prt") if c.form.isalpha()]
    lem = v.lemma.lower()
    return (lem + " " + prt[0]) if prt else lem, lem


COARSE = {"transfer": "transfer", "take": "transfer", "put": "transfer", "move": "transfer", "throw": "transfer",
          "send": "transfer", "lose": "transfer", "find": "transfer",
          "communicate": "communicate", "social": "communicate", "read": "communicate",
          "contact": "act_on", "cut": "act_on", "body": "act_on", "change": "act_on",
          "perceive": "perceive", "think": "perceive", "feel": "perceive",
          "create": "create", "consume": "consume", "help": "help", "compete": "compete"}


def coarse_event(ev):
    return COARSE.get(ev, ev)


def event_name(lemma, base):
    if base in PLACEMENT:
        return "put"
    if " " in lemma:
        ln = wn.lexname(lemma.replace(" ", "_"), "v")
        if ln in LEX_EVENT and lemma not in EVENT_OVERRIDE:
            return LEX_EVENT[ln]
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
    if base == "make" and "obj" in sl and is_money(T, sl["obj"]):
        lemma = base = "earn"
    if lemma_override:
        lemma, base = lemma_override, lemma_override.split()[0]
    mapping, cid = vn_roles(lemma, sl, T)
    if cid is None and lemma != base:
        mapping, cid = vn_roles(base, sl, T)
    roles = {}
    dbg = {}
    for k, i in sl.items():
        r = VNROLE.get(mapping.get(k), None) if k in mapping else None
        LOCP = ("pp:in", "pp:at", "pp:on", "pp:inside", "pp:near", "pp:under", "pp:behind", "pp:beside", "pp:outside",
                "pp:across", "pp:around", "pp:over", "pp:by", "pp:along", "pp:through", "pp:within", "pp:throughout")
        if k in LOCP and mapping.get(k) in ("Destination", "Goal", "Asset", "Instrument", "Theme", "Co-Patient", "Source",
                                            "Extent", "Value", "Result", "Trajectory", "Initial_Location", None) and \
                base not in PLACEMENT and not (base in ("hit", "throw", "kick", "aim", "shoot", "point") and k == "pp:at"):
            g = generic_role(k, T, i, base)
            if g in ("location", "time", "amount"):
                r = g
        elif k in ("pp:to", "pp:into", "pp:onto", "pp:toward", "pp:towards") and mapping.get(k) in (
                "Result", "Trajectory", "Location", "Theme", "Destination", "Goal"):
            r = "goal"
        elif k in ("pp:from", "pp:out of", "pp:off") and mapping.get(k) in ("Trajectory", "Location", "Theme", "Result"):
            r = "source"
        vr = mapping.get(k)
        if k in mapping and vr not in VNROLE:
            r = generic_role(k, T, i, base)
        if k == "pp:with" and vr not in ("Instrument",) and base not in ("fill", "load", "cover", "stuff", "pack", "feed", "provide", "supply", "present", "equip", "serve"):
            g = generic_role(k, T, i, base)
            if g == "instrument":
                r = g
        if k in ("pp:from", "pp:out of", "pp:off", "pp:off of") and r not in ("agent", "recipient", "source"):
            r = "source"
        if k in ("obj",) and vr in ("Experiencer", "Co-Agent", "Predicate", "Co-Theme", "Co-Patient"):
            r = "theme"
        if k == "subj" and vr in ("Theme", "Patient") and not passive and (is_animate(T, i) or "obj" in sl):
            r = "agent"
        if k == "obj" and vr == "Recipient" and not is_animate(T, i) and T[i].upos != "PROPN":
            r = "theme"
        if k == "obj" and cid and re.search(r"-(39\.7|37\.1\.3|54\.5)", cid) and "iobj" not in sl:
            r = "theme"      # feeding, questioning, billing: the person acted on is the theme
        if k == "obj" and vr in ("Destination", "Goal", "Location") and "iobj" not in sl and not any(
                x.startswith("pp:") for x in sl) and event_name(*verb_lemma(T, v)) not in ("move",):
            r = "theme"
        if k.startswith("pp:") and (base, k[3:]) in PP_THEME:
            r = "theme"
        if k == "iobj" and "obj" in sl and r not in ("recipient", "beneficiary"):
            r = "beneficiary" if event_name(*verb_lemma(T, v)) == "create" else "recipient"
        if k == "obj" and "iobj" in sl and r in ("recipient", "beneficiary"):
            r = "theme"
        if k == "obj" and vr in ("Theme",) and is_animate(T, i) and base in RECIPIENT_OBJ:
            r = "recipient"
        if r is None:
            r = generic_role(k, T, i, base)
        if k == "obj" and r == "attribute" and T[i].upos in ("NOUN", "PROPN", "NUM", "PRON") and (
                T[i].upos != "NOUN" or any(c.deprel in ("nummod", "det", "nmod:poss") for c in T.children(i)) or
                T[i].xpos == "NNS"):
            r = "theme"      # "kept 12 shells": an object noun phrase isn't a predicate attribute
        if r is None or r in ("co-agent", "attribute"):
            dbg[k] = (mapping.get(k), "dropped:%s" % r)
            continue
        # time and location adjuncts are recognised by their filler whatever VerbNet says
        if k.startswith("pp:") or k in ("tmod", "npadj"):
            g = generic_role(k, T, i, base)
            if g in ("time",):
                r = g
        if r in roles and r == "location" and (noun_cats(T[i]) & {"location", "structure"} or T[i].upos == "PROPN") and not (
                noun_cats(T[roles[r][1]]) & {"location", "structure"} or T[roles[r][1]].upos == "PROPN"):
            dbg[roles[r][0]] = (mapping.get(roles[r][0]), "collision:%s" % r)
            roles[r] = (k, i)
            continue
        if r in roles:
            dbg[k] = (mapping.get(k), "collision:%s" % r)
        else:
            dbg[k] = (mapping.get(k), r)
        roles.setdefault(r, (k, i))
    if "theme" not in roles:
        for r in ("location", "instrument") + (("source",) if event_name(lemma, base) != "move" else ()):
            if r in roles and roles[r][0] == "obj":
                roles["theme"] = roles.pop(r)
                break
    # canonical layer ------------------------------------------------------------
    ev = event_name(lemma, base)
    fill = {r: mention(T, i, antecedents) for r, (k, i) in roles.items()}
    slot_of = {r: k for r, (k, i) in roles.items()}
    idx_of = {r: i for r, (k, i) in roles.items()}
    # money is an amount; a measured quantity (3 miles) is an amount
    for r in ("theme", "location", "goal", "source", "attribute"):
        if r in fill and "amount" not in fill and (is_money(T, idx_of[r]) or is_measure(T, idx_of[r])) and r != "source":
            fill["amount"] = fill.pop(r)
            # "3 kilograms of flour": the substance stays the theme
            if r == "theme" and is_measure(T, idx_of[r]):
                of = [c for c in T.children(idx_of[r]) if c.deprel.startswith("nmod") and any(g.form.lower() == "of" for g in T.children(c.i, "case"))]
                if of:
                    fill["theme"] = mention(T, of[0].i, antecedents)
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
    if base in SWAP_ONLY_IF_GIVER or lemma in ("take from",) or (
            base not in TAKE_VERBS and (ev == "transfer" and wn.lexname(base, "v") == "verb.possession")):
        src = None
        for r in ("source", "agent_from"):
            if r in fill:
                src = r
        if src and (fill_is_person(T, fill[src]) or (base in ("buy", "purchase", "order", "rent", "hire") and is_seller(fill[src]))) and "agent" in fill:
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
    if ev == "move" and "agent" not in fill and slot_of.get("theme") == "subj" and not passive and "theme" in fill and fill_is_animate(T, fill["theme"]):
        fill["agent"] = fill.pop("theme")
    if ev == "move":
        for r, k in list(slot_of.items()):
            if r in fill and k in ("pp:to", "pp:into", "pp:toward", "pp:towards", "pp:onto") and r in ("location",):
                fill["goal"] = fill.pop(r)
    if ev != "move" and "goal" in fill and "recipient" not in fill and fill_is_human(T, fill["goal"]) and slot_of.get("goal") in ("pp:to", "iobj", "pp:toward", "pp:towards"):
        fill["recipient"] = fill.pop("goal")
    if ev in ("transfer", "communicate") and slot_of.get("theme") == "obj" and "recipient" not in fill \
            and not (cid and re.search(r"-(39\.7|37\.1\.3|54\.5)", cid)) \
            and "theme" in fill and fill_is_person(T, fill["theme"]) and (
                base in RECIPIENT_OBJ or "amount" in fill or "instrument" in fill or
                any(k in ("pp:about", "pp:with") for k in slot_of.values())):
        fill["recipient"] = fill.pop("theme")
        if "instrument" in fill and slot_of.get("instrument") == "pp:with":
            fill["theme"] = fill.pop("instrument")     # "supplied Kim with food"
        for r, k in list(slot_of.items()):
            if k in ("pp:about", "pp:on", "pp:regarding") and r in fill and "theme" not in fill:
                fill["theme"] = fill.pop(r)
    # VerbNet class groups where the class says more than the verb's WordNet file
    if cid:
        num = re.search(r"-(\d+)(?:\.(\d+))?", cid)
        top = num.group(1) if num else ""
        sub = top + "." + (num.group(2) or "") if num else ""
        vnev = {"26": "create", "39": "consume", "13": "transfer", "11": "transfer", "9": "put", "10": "take",
                "51": "move", "37": "communicate", "30": "perceive", "17": "throw"}.get(top)
        if sub in ("45.3",):
            vnev = "create"
        if vnev and ev not in ("compete", "lose", "find", "help") and base not in EVENT_OVERRIDE:
            ev = vnev
    # caused motion: acting on something so it goes somewhere is a transfer of place
    if coarse_event(ev) == "act_on" and any(r in fill for r in ("goal", "source", "recipient")):
        ev = "move"
    # handing over a message, story or news is communication, whatever the verb
    if ev == "transfer" and "theme" in fill and fill["theme"].get("upos") == "NOUN" and \
            wn.lexname((fill["theme"].get("head") or "").lower(), "n") == "noun.communication":
        ev = "communicate"
    # amounts as numbers
    if "amount" in fill:
        a = fill["amount"]
        if a.get("num") is None and a.get("sent") == T.w[0].sent and a.get("i") and not a.get("wh"):
            # "a fee of $20", "the price of twenty dollars": the number sits lower in the phrase
            from .quantity import number as qnumber
            for k2 in T.subtree(a["i"]):
                x = T[k2]
                if k2 != a["i"] and (x.upos == "NUM" or re.search(r"\d", x.form)) and qnumber(x) is not None:
                    a = dict(a); a["num"] = num_value(x, T) or float(qnumber(x)); break
            fill["amount"] = a
        if a.get("num") is not None:
            a = dict(a); a["head"] = str(a["num"])
            fill["amount"] = a
    # wh-adverbs ask about a role: where / when / why / how
    for c in T.children(v.i):
        lw_ = c.form.lower()
        if c.deprel.startswith("advmod") and lw_ in ("where", "when", "why", "how") and not any(
                g.form.lower() in ("many", "much", "long", "far", "often", "old") for g in T.children(c.i)):
            r = {"where": ("goal" if coarse_event(ev) == "transfer" and ev in ("move", "put") or base in PLACEMENT else "location"),
                 "when": "time", "why": "reason", "how": "manner"}[lw_]
            if r not in fill:
                fill[r] = {"head": lw_, "text": c.form, "i": c.i, "sent": c.sent, "num": None, "upos": c.upos, "wh": True}
        elif c.deprel.startswith("advmod") and lw_ == "how":
            g = [g for g in T.children(c.i) if g.form.lower() in ("long", "far", "often", "much", "many")]
            if g and g[0].form.lower() in ("long", "far"):
                r = "duration" if g[0].form.lower() == "long" else "amount"
                fill.setdefault(r, {"head": "how " + g[0].form.lower(), "text": "how " + g[0].form, "i": c.i, "sent": c.sent,
                                    "num": None, "upos": "ADV", "wh": True})
    for r, f in list(fill.items()):
        if f and f.get("i") and f.get("sent") == T.w[0].sent and any(
                d.form.lower() == "whose" for d in T.children(f["i"])):
            f["wh"] = True; f["asks"] = "owner"
    # "How much did the pen cost?": a bare 'how much' asks for an amount
    for r, f in list(fill.items()):
        if f and f.get("wh") and (f.get("head") or "").lower() == "much" and r != "amount" and "amount" not in fill:
            fill["amount"] = fill.pop(r)
            if base == "cost" and "agent" not in fill and "theme" not in fill:
                pass
    if base == "cost" and "amount" in fill and fill["amount"].get("wh") and "agent" in fill and "theme" not in fill:
        fill["theme"] = fill.pop("agent")
    # wh-words in prepositional slots take the preposition's plain role
    for r, f in list(fill.items()):
        if f and f.get("wh") and f.get("head") in ("what", "who", "whom", "which"):
            k = slot_of.get(r)
            if k and k.startswith("pp:"):
                g = {"with": "instrument", "from": "source" if f.get("head") == "what" else "agent", "to": "recipient" if f.get("head") in ("who", "whom") else "goal",
                     "in": "location", "at": "location", "on": "location", "for": "beneficiary" if f.get("head") in ("who", "whom") else "theme",
                     "about": "theme", "into": "goal"}.get(k[3:])
                if g and g != r and g not in fill:
                    fill[g] = fill.pop(r)
    # "3 kilograms of flour": the number is an amount, the substance is the theme
    th = fill.get("theme")
    if th and th.get("num") is not None and th.get("sent") == T.w[0].sent and th.get("i") and \
            T[th["i"]].lemma.lower() in MEASURE_WORDS | {"kilo", "kilogram", "litre", "liter", "metre", "meter", "gram", "ounce", "cup", "spoonful", "teaspoon", "tablespoon"} \
            and "amount" not in fill:
        of = [c for c in T.children(th["i"]) if c.deprel.startswith("nmod") and any(g.form.lower() == "of" for g in T.children(c.i, "case"))]
        if of:
            a = dict(th); a["head"] = str(th["num"]); fill["amount"] = a
            fill["theme"] = mention(T, of[0].i, antecedents)
    # "at the top of the hill" -> hill
    for r in ("location", "goal", "source"):
        f = fill.get(r)
        if f and f.get("upos") == "NOUN" and f.get("sent") == T.w[0].sent and f.get("i") and T[f["i"]].lemma.lower() in PLACE_PARTS:
            for c in T.children(f["i"]):
                if c.deprel.startswith("nmod") and any(g.form.lower() == "of" for g in T.children(c.i, "case")):
                    fill[r] = mention(T, c.i, antecedents); break
    # event nouns as arguments: "Mia's donation ..." -> Mia acts; "the repair of the car" -> the car
    for r in ("agent", "theme"):
        f = fill.get(r)
        if not f or f.get("upos") != "NOUN" or f.get("sent") != T.w[0].sent or not f.get("i"):
            continue
        hw_ = T[f["i"]]
        light = hw_.lemma.lower() in CONTAINER_NOUNS and f.get("num") is None
        act = r == "theme" and f.get("num") is None and wn.lexname(hw_.lemma.lower(), "n") == "noun.act"
        if nominal_verbs(hw_.lemma.lower()) or light or act:
            for c in T.children(hw_.i):
                if r == "agent" and c.deprel.startswith("nmod:poss") and not light:
                    fill[r] = mention(T, c.i, antecedents); break
                if r == "theme" and c.deprel.startswith("nmod") and any(g.form.lower() == "of" for g in T.children(c.i, "case")):
                    nf = mention(T, c.i, antecedents)
                    if nf.get("num") is None and f.get("num") is not None and not light:
                        break
                    fill[r] = nf; break
    # "two days ago"
    if "time" not in fill:
        for k2 in sorted(_clause_tokens(T, v.i)):
            if T[k2].form.lower() == "ago":
                x = T[k2]
                host = T[x.head] if x.head and x.head != v.i and T[x.head].upos == "NOUN" else None
                span = sorted(set(T.subtree(host.i if host else x.i)) | {x.i})
                fill["time"] = {"head": "ago", "text": " ".join(T[j].form for j in span), "i": x.i, "sent": x.sent,
                                "num": None, "upos": "ADV"}
                break
    # adjuncts the parser hung lower in the clause: a time phrase or a place phrase anywhere in it
    used_i = {(f.get("sent"), f.get("i")) for f in fill.values() if f}
    if "time" not in fill or ("location" not in fill and base not in PLACEMENT):
        for k2 in sorted(_clause_tokens(T, v.i)):
            x = T[k2]
            if (x.sent, x.i) in used_i or x.i == v.i:
                continue
            cs = [g.form.lower() for g in T.children(x.i) if g.deprel == "case"]
            if x.upos in ("NOUN", "PROPN", "NUM") and cs and cs[0] in ("on", "in", "at", "during", "before", "after", "since", "until", "by", "over") \
                    and "time" not in fill and _timey(x) and not any(d.form.lower() in ("a", "an", "each", "every", "per") for d in T.children(x.i)):
                fill["time"] = mention(T, x.i, antecedents); continue
            if x.upos in ("ADV", "NOUN") and x.deprel in ("advmod", "obl:tmod", "nmod:tmod", "obl:npmod") and x.form.lower() in (
                    "yesterday", "today", "tomorrow", "tonight", "earlier", "later", "recently") and "time" not in fill:
                fill["time"] = mention(T, x.i, antecedents); continue
            if x.upos in ("NOUN", "PROPN") and cs and cs[0] in ("in", "at", "near", "inside", "outside", "behind", "under", "beside", "on") \
                    and "location" not in fill and base not in PLACEMENT and (noun_cats(x) & {"location", "structure"} or (
                        x.upos == "PROPN" and x.form[:1].isupper())) and not _timey(x):
                fill["location"] = mention(T, x.i, antecedents)
    # money is never a time ("spent 10 dollars" mapped through VerbNet's Duration)
    if "time" in fill and fill["time"].get("kind") == "money" and "amount" not in fill:
        fill["amount"] = fill.pop("time")
    # slots that got no role but carry a number of time units: "for 3 hours"
    used_i = {f.get("i") for f in fill.values() if f}
    for k, i in sl.items():
        if i in used_i or "duration" in fill:
            continue
        f = mention(T, i, antecedents)
        if f.get("kind") == "duration" and f.get("num") is not None:
            f = dict(f); f["head"] = f.get("unit") or f["head"]
            fill["duration"] = f
    # a proportion of something is what the event acts on, never a time
    for r in ("time", "location", "goal"):
        f = fill.get(r)
        if f and f.get("proportion") is not None:
            fill.pop(r)
            fill["amount" if f.get("kind") == "money" and "amount" not in fill else ("theme" if "theme" not in fill else r)] = f
    # durations: a number of time units ("for 3 hours", "has 3 hours", "takes her 45 minutes", "in five days")
    for r in ("theme", "amount", "time", "goal", "location", "attribute"):
        f = fill.get(r)
        if f and f.get("kind") == "duration" and f.get("num") is not None and "duration" not in fill:
            d = dict(f) if r == "time" else dict(fill.pop(r))    # a time phrase stays a time and is also a duration
            d["head"] = d.get("unit") or d["head"]
            fill["duration"] = d
    # rates: attach the denominator ("per hour", "each", "apiece") to the quantity it divides
    from .quantity import relations_in
    rels = [x for x in relations_in(T, antecedents) if _in_clause(T, v.i, x["i"])]
    for r, f in fill.items():
        if not f or f.get("num") is None:
            continue
        for x in rels:
            if x["type"] == "rate" and abs(float(x["value"]) - float(f["num"])) < 1e-9:
                f["per"] = x["per"]
                if x.get("per_value") is not None:
                    f["per_value"] = float(x["per_value"])
    if "rateper" in sl:
        for r in ("amount", "theme"):
            if r in fill and fill[r].get("num") is not None and "per" not in fill[r]:
                fill[r]["per"] = T[sl["rateper"]].lemma.lower()
    from . import calibrate
    fill = calibrate.apply(T, v, fill, sl, {"ev": ev, "base": base, "placement": int(base in PLACEMENT or ev == "put"),
                                            "passive": int(passive)}, antecedents)
    calib_info = fill.pop("_calib", None)
    if "amount" in fill and fill["amount"].get("num") is not None and fill["amount"].get("head") != str(fill["amount"]["num"]):
        a = dict(fill["amount"]); a["head"] = str(a["num"]); fill["amount"] = a
    if "duration" in fill and fill["duration"].get("unit"):
        d = dict(fill["duration"]); d["head"] = d["unit"]; fill["duration"] = d
    neg = any(c.form.lower() in NEG_WORDS and c.deprel in ("advmod", "det", "neg") for c in T.children(v.i))
    quantities = clause_quantities(T, v.i, fill)
    numbers = {}
    for r, f in fill.items():
        if f and f.get("num") is not None and r not in ("amount", "duration"):
            numbers[f["head"].lower() if f.get("upos") != "PROPN" else f["head"]] = f["num"]
    # counted nouns elsewhere in the clause ("read 40 pages of the novel")
    for q in quantities:
        if q["kind"] == "count" and q["noun"] and q["noun"] not in numbers and q["noun"] not in ("$",):
            numbers[q["noun"]] = int(q["value"]) if q["value"] == int(q["value"]) else q["value"]
    from .answer import filler_type, asks as _asks
    for r, f in list(fill.items()):
        if f and "type" not in f:
            f = dict(f); f["type"] = filler_type(T, f); fill[r] = f
    return {"event": ev, "pred": lemma, "vn": cid, "roles": {r: f for r, f in fill.items() if f},
            "numbers": numbers, "neg": neg, "voice": "passive" if passive else "active",
            "quantities": quantities, "relations": rels, "_calib": calib_info,
            "sent": v.sent, "i": v.i, "_dbg": {k: (sl[k], a, b) for k, (a, b) in dbg.items()}}


CLAUSE_EDGES = ("conj", "advcl", "ccomp", "acl", "acl:relcl", "parataxis", "xcomp", "csubj", "advcl:relcl")


def _clause_tokens(T, v):
    """Tokens of predicate v's own clause (not nested clauses)."""
    out, st = [], [v]
    while st:
        k = st.pop()
        out.append(k)
        for c in T.children(k):
            if c.deprel in CLAUSE_EDGES and c.upos in ("VERB", "AUX") and c.i != v:
                continue
            st.append(c.i)
    return set(out)


def _in_clause(T, v, i):
    return i in _clause_tokens(T, v)


def clause_quantities(T, v, fill):
    """Every number in the predicate's clause: value, the noun it counts, unit, kind, per, and
    the role that noun fills (None if it fills none), so no number is lost."""
    from .quantity import number as qnumber, unit_of, unit_kind
    toks = _clause_tokens(T, v)
    role_of = {}
    for r, f in fill.items():
        if f and f.get("sent") == T.w[0].sent and f.get("i"):
            role_of[f["i"]] = r
    out = []
    for k in sorted(toks):
        w = T[k]
        val = qnumber(w)
        if val is None or not (w.upos == "NUM" or re.search(r"\d", w.form)):
            continue
        noun = T[w.head] if w.head and w.deprel in ("nummod", "nummod:gov", "compound") else w
        unit = unit_of(T, noun.i) if noun.upos in ("NOUN", "SYM", "PROPN") else None
        if noun.form in ("$",):
            unit = "dollar"
        q = {"value": float(val), "noun": noun.lemma.lower() if noun is not w else None, "unit": unit,
             "kind": unit_kind(unit) if unit else "number", "role": role_of.get(noun.i) or role_of.get(w.i),
             "i": w.i, "sent": w.sent}
        if w.form.endswith("%"):
            q["kind"] = "percent"
        out.append(q)
    return out


TAKE_VERBS = {"take", "steal", "grab", "snatch", "rob", "withdraw", "remove", "seize", "swipe", "pinch", "nick",
              "pocket", "confiscate", "extract", "pull", "pick", "collect", "buy", "purchase", "rent", "hire"} - SWAP_ONLY_IF_GIVER


SELLERS = {"store", "shop", "bakery", "market", "supermarket", "company", "firm", "vendor", "seller", "dealer", "cafe",
           "café", "restaurant", "pharmacy", "bookstore", "bookshop", "florist", "butcher", "grocer", "grocery", "stall",
           "kiosk", "boutique", "dealership", "website", "outlet", "farm", "nursery", "mall", "garage", "agency", "business"}


def is_seller(f):
    h = (f.get("head") or "").lower()
    return h in SELLERS or f.get("upos") == "PROPN"


def fill_is_human(T, f):
    """A person (not an organisation or a place)."""
    if f is None:
        return False
    if f.get("pron") in PERSON_PRON or (f.get("upos") == "PROPN" and not (wn.categories((f.get("head") or "").lower()) & {"location", "structure"})):
        return True
    h = (f.get("head") or "").lower()
    return "person" in wn.categories(h)


def fill_is_person(T, f):
    if f is None:
        return False
    if f.get("pron") in PERSON_PRON or f.get("upos") == "PROPN":
        return True
    h = (f.get("head") or "").lower()
    return bool(wn.categories(h) & {"person", "organization"})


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


def alt_signatures(trees, frames):
    """Stability of each frame under the beam's runner-up tree: 2 same frame, 1 different, 0 gone.
    Only sentences whose runner-up tree differs are re-read, and only when the difference touches
    a frame's own clause or fillers; everything else is reused from the best tree."""
    from .pipeline import Word
    out = {}
    changed = {}
    for T in trees:
        if not T.w or T.w[0].head2 is None:
            return None
        diff = {w.i for w in T.w if (w.head2, w.deprel2) != (w.head, w.deprel)}
        changed[T.w[0].sent] = diff
    need = set()
    full = bool(os.environ.get("NNSTRUCT_ALT_FULL"))     # the old way, for comparison
    for fr in frames:
        diff = changed.get(fr["sent"], set())
        if full:
            need.add(fr["sent"]); continue
        if not diff:
            out[(fr["sent"], fr["i"])] = 2
            continue
        T = [t for t in trees if t.w[0].sent == fr["sent"]][0]
        foot = set(_clause_tokens(T, fr["i"])) if fr["i"] <= len(T.w) else set()
        for f in fr["roles"].values():
            if f and f.get("sent") == fr["sent"] and f.get("i"):
                foot |= set(T.subtree(f["i"]))
        # a changed token matters if it, or its old or new head, is in the frame's footprint
        touched = any(k in foot or T[k].head in foot or T[k].head2 in foot for k in diff)
        if not touched:
            out[(fr["sent"], fr["i"])] = 2
        else:
            need.add(fr["sent"])
    if need:
        alts = []
        for T in trees:
            if T.w[0].sent in need:
                ws = []
                for w in T.w:
                    d = w.as_dict(); d["head"], d["deprel"] = w.head2, w.deprel2
                    ws.append(Word(**d))
                alts.append(Tree(ws))
            else:
                alts.append(T)
        alt_sig = {(f["sent"], f["i"]): signature(f) for f in frames_from_trees(alts, _alt=True, _only=need)}
        for fr in frames:
            key = (fr["sent"], fr["i"])
            if fr["sent"] in need and key not in out:
                a = alt_sig.get(key)
                out[key] = 2 if a == signature(fr) else (1 if a is not None else 0)
    return out


def frames_from_trees(trees, _alt=False, _only=None):
    ants = coref(trees)
    out = []
    for T in trees:
        if _only is not None and T.w[0].sent not in _only:
            continue
        covered = set()
        res = []
        for v in predicates(T):
            fr = light_verb_frame(T, v, ants) or use_frame(T, v, ants) or support_frame(T, v, ants)
            if fr is None:
                fr = make_frame(T, v, ants)
            covered.update(fr.get("covers", []))
            res.append((v.i, fr))
        if not res:
            root = [w for w in T.w if w.deprel == "root"]
            if root:
                nf = nominal_frame(T, root[0], ants)
                if nf is not None:
                    res.append((root[0].i, nf))
        # copulas, existentials, relational and operation nouns (predication.py)
        from .predication import predication_frames
        have = {i for i, _ in res}
        for pf in predication_frames(T, ants):
            if pf["event"] == "be" and pf["i"] in have:
                continue
            res.append((pf["i"], pf))
        out.extend(fr for i, fr in res if i not in covered or fr.get("via"))
    from .answer import asks as _asks
    from . import confidence as _conf
    tree_of = {T.w[0].sent: T for T in trees}
    try:
        from .pipeline import _models
        _amb = _models()["tagger"].amb
    except Exception:
        _amb = None
    alt = None if _alt or os.environ.get("NNSTRUCT_NOALT") else alt_signatures(trees, out)
    for fr in out:
        if alt is not None:
            fr["_stable"] = alt.get((fr["sent"], fr["i"]), 0)
        a = _asks(fr, tree_of.get(fr["sent"]))
        if a:
            fr["asks"] = a
        else:
            T_ = tree_of.get(fr["sent"])
            if T_ is not None and T_.w[-1].form == "?" and T_.w[0].lemma.lower() in ("be", "do", "have", "can", "will", "would",
                                                                                   "should", "could", "may", "must", "shall"):
                fr["asks"] = {"role": None, "type": "YESNO", "lat": None, "unit": None}
        T_ = tree_of.get(fr["sent"])
        if T_ is not None and not _alt:
            fr["confidence"] = _conf.score(fr, T_, _amb)
    # "there" refers back to the last place mentioned
    last_place = None
    for fr in out:
        for r in ("location", "goal"):
            f = fr["roles"].get(r)
            if f and (f.get("head") or "").lower() in ("there",) and last_place is not None:
                g = dict(last_place); g["text"] = f.get("text"); g["pron"] = "there"
                fr["roles"][r] = g
        for r in ("goal", "location", "source"):
            f = fr["roles"].get(r)
            if f and (f.get("head") or "").lower() not in ("there", "here", "where", "home", "away", "back"):
                last_place = f
    return out


def light_verb_frame(T, v, ants):
    """'made a payment of $5 to Kim' -> pay; 'gave Kim a call' -> call."""
    if v.lemma.lower() not in LIGHT_VERBS:
        return None
    o = T.child(v.i, "obj")
    if o is None or o.upos != "NOUN":
        return None
    if v.lemma.lower() in ("put", "place", "carry", "take", "have", "get", "give") and (
            o.xpos == "NNS" or any(c.deprel in ("nmod:poss", "nummod") or c.deprel == "amod" and c.upos == "ADJ"
                                   for c in T.children(o.i))) and o.lemma.lower() not in ("payment", "call", "phone call"):
        return None          # "put her ring in a pouch", "gave him two brushes": objects, not events
    verbs = nominal_verbs(o.lemma.lower())
    if not verbs:
        return None
    vb = verbs[0]
    extra = {}
    for c in T.children(o.i):
        if c.deprel in ("compound", "nummod", "amod", "nmod:npmod") and is_money(T, c.i):
            extra["money"] = c.i
        if c.deprel.startswith("nmod"):
            p = prep_of(T, c)
            if p == "of":
                extra["obj"] = c.i
            elif p == "for" and o.lemma.lower() in ("order", "request", "search", "application", "demand", "bid",
                                                     "reservation", "booking", "appeal", "call", "hunt", "look"):
                extra.setdefault("obj", c.i)      # "placed an order for six chairs" -> ordered six chairs
            elif p:
                extra["pp:" + p] = c.i
    excl_extra = ()
    if "obj" not in extra and o.lemma.lower() in ("order", "request", "search", "application", "demand", "bid",
                                                  "reservation", "booking", "appeal", "hunt"):
        fo = [c for c in T.children(v.i) if c.deprel.startswith("obl") and prep_of(T, c) == "for"]
        if fo:
            extra["obj"] = fo[0].i
            excl_extra = (fo[0].i,)
    io = T.child(v.i, "iobj")
    if io is not None and v.lemma.lower() == "give" and vb not in ("pay", "give", "tip", "donate", "present", "offer"):
        # "gave the ball a kick" = kicked the ball; "gave Kim a call" = called Kim
        extra["obj"] = io.i
    sl, passive = slots(T, v)
    fr = make_frame(T, v, ants, lemma_override=vb, extra_slots=extra, exclude=(o.i,) + excl_extra + ((io.i,) if "obj" in extra and io is not None and extra["obj"] == io.i else ()))
    if v.lemma.lower() in ("get", "receive", "take") and vb not in ("walk", "ride", "nap", "shower", "bath", "look"):
        ro = fr["roles"]
        src = ro.get("source")
        if src is not None and fill_is_person(T, src) and "agent" in ro:
            ro["recipient"] = ro.pop("agent"); ro["agent"] = ro.pop("source")
    fr["light"] = v.lemma.lower()
    return fr


def nominal_frame(T, r, ants):
    """Copular sentences about an event noun: "Tim's payment for the car was $300",
    "The cost of the pen was $2" -> a frame for the noun's verb."""
    if T.child(r.i, "cop") is None:
        return None
    sj = T.child(r.i, "nsubj")
    if sj is None or sj.upos != "NOUN":
        return None
    verbs = nominal_verbs(sj.lemma.lower()) or (["cost"] if sj.lemma.lower() in ("cost", "price") else [])
    if not verbs:
        return None
    extra = {}
    for c in T.children(sj.i):
        if c.deprel == "nmod:poss":
            extra["subj"] = c.i
        elif c.deprel.startswith("nmod"):
            p = prep_of(T, c)
            if p == "of":
                extra["obj"] = c.i
            elif p:
                extra["pp:" + p] = c.i
    if is_money(T, r.i) or r.upos == "NUM":
        extra["money"] = r.i
    if not extra:
        return None
    fr = make_frame(T, r, ants, lemma_override=verbs[0], extra_slots=extra, exclude=tuple(
        c.i for c in T.children(r.i)))
    if verbs[0] == "cost" and "obj" in extra:
        fr["roles"] = {"theme": mention(T, extra["obj"], ants)}
        if "money" in extra:
            a = dict(mention(T, r.i, ants))
            if a.get("num") is not None:
                a["head"] = str(a["num"])
            fr["roles"]["amount"] = a
        if "subj" in extra:
            fr["roles"]["agent"] = mention(T, extra["subj"], ants)
        fr["numbers"] = {}
    fr["nominal"] = sj.lemma.lower()
    return fr


SUPPORT_VERBS = {"go", "come", "cost", "take", "happen", "occur", "run", "amount", "total", "last", "be"}


def support_frame(T, v, ants):
    """An event noun as subject of a support verb: "Ana's payment of $50 went to the landlord",
    "Mia's purchase of the car cost $300" -> the noun's own verb with the noun's dependents."""
    if v.lemma.lower() not in SUPPORT_VERBS:
        return None
    sj = T.child(v.i, "nsubj")
    if sj is None or sj.upos != "NOUN":
        return None
    verbs = nominal_verbs(sj.lemma.lower())
    if not verbs:
        return None
    extra = {}
    for c in T.children(sj.i):
        if c.deprel.startswith("nmod:poss"):
            extra["subj"] = c.i
        elif c.deprel.startswith("nmod"):
            p = prep_of(T, c)
            if p == "of":
                extra["money" if is_money(T, c.i) else "obj"] = c.i
            elif p:
                extra["pp:" + p] = c.i
    for c in T.children(v.i):
        if c.deprel == "obj" and (is_money(T, c.i) or T[c.i].upos == "NUM"):
            extra["money"] = c.i
        elif c.deprel.startswith("obl"):
            p = prep_of(T, c)
            if p:
                extra.setdefault("pp:" + p, c.i)
    if "subj" not in extra:
        return None
    fr = make_frame(T, v, ants, lemma_override=verbs[0], extra_slots=extra,
                    exclude=tuple(c.i for c in T.children(v.i)))
    fr["nominal"] = sj.lemma.lower()
    fr["i"] = v.i
    return fr


def copula_frame(T, r, ants):
    """"What is the capital of France?", "Paris is the capital of France." -> be(theme, attribute)."""
    from .answer import filler_type
    if T.child(r.i, "cop") is None:
        return None
    sj = T.child(r.i, "nsubj")
    if sj is None:
        return None
    th = mention(T, sj.i, ants)
    at = mention(T, r.i, ants)
    th["type"] = filler_type(T, th); at["type"] = filler_type(T, at)
    roles = {"theme": th, "attribute": at}
    loc = [c for c in T.children(r.i) if c.deprel.startswith("obl") and prep_of(T, c) in ("in", "at", "on", "near")]
    if loc and r.upos not in ("NOUN", "PROPN"):
        roles["location"] = mention(T, loc[0].i, ants)
    return {"event": "be", "pred": "be", "vn": None, "roles": roles, "numbers": {}, "neg": any(
        c.form.lower() in NEG_WORDS for c in T.children(r.i)), "voice": "active", "quantities": [], "relations": [],
        "sent": r.sent, "i": r.i, "_dbg": {}}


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
               "coat": "paint", "photo": "photograph", "photograph": "photograph", "picture": "photograph",
               "snapshot": "photograph", "scrub": "scrub", "stir": "stir", "shake": "shake", "squeeze": "squeeze",
               "wipe": "wipe", "sweep": "sweep", "dust": "dust", "tidy": "tidy", "rub": "rub", "tap": "tap",
               "knock": "knock", "nudge": "nudge", "check": "check", "inspection": "inspect", "tour": "tour",
               "ride": "ride", "lift": "lift", "haircut": "cut", "trim": "trim", "bath": "bathe", "rinse": "rinse",
               "throw": "throw", "toss": "toss", "punch": "punch", "pull": "pull", "wash": "wash",
               "clean": "clean", "cut": "cut", "trim": "trim", "try": "try", "ring": "call", "hand": "help",
               "lift": "lift", "boost": "boost", "shove": "shove", "tug": "tug", "squeeze": "squeeze",
               "glance": "glance", "nudge": "nudge", "slap": "slap", "pat": "pat", "wave": "wave",
               "shout": "shout", "yell": "yell", "bath": "bathe", "polish": "polish", "brush": "brush",
               "scrub": "scrub", "rinse": "rinse", "paint": "paint", "coat": "coat", "haircut": "cut",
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
    """The frame for the main event of the last sentence. When a follow-up sentence refers back
    with a pronoun, it inherits the scene's place and time if it states none itself."""
    fr = _main_frame(frames, trees)
    if fr is not None and not fr["roles"]:
        same = [f for f in frames if f["sent"] == fr["sent"] and f["roles"]]
        if same:
            fr = max(same, key=lambda f: len(f["roles"]))
    if fr is None or len(trees) < 2:
        return fr
    prons = [f for f in fr["roles"].values() if f and f.get("pron") and f.get("pron") != "there"]
    if not prons:
        return fr
    prev = [f for f in frames if f["sent"] < fr["sent"]]
    for r in ("location", "time"):
        if r not in fr["roles"]:
            for p_ in reversed(prev):
                if r in p_["roles"]:
                    fr = dict(fr); fr["roles"] = dict(fr["roles"]); fr["roles"][r] = p_["roles"][r]
                    break
    return fr


def _main_frame(frames, trees):
    if not frames:
        return None
    last = trees[-1].w[0].sent
    fs = [f for f in frames if f["sent"] == last] or frames
    whs = [f for f in fs if any(r.get("wh") for r in f["roles"].values())]
    if whs:
        # a question: the most specific frame that holds the wh-phrase (operation > relation > verb > be)
        rank = {"operation": 0, "relation": 1}
        whs.sort(key=lambda f: (rank.get(f["event"], 2 if f.get("kind") != "predication" else 3),
                                -len(f["roles"])))
        best = whs[0]
        if best.get("kind") == "predication" and best["event"] in ("be", "exist"):
            verb = [f for f in whs if f.get("kind") != "predication"]
            if verb:
                return verb[0]
        return best
    nonpred = [f for f in frames if f.get("kind") != "predication"]
    fr = _main_frame_verbs(nonpred, trees) if nonpred else None
    if fr is not None and fr["sent"] == last:
        return fr
    preds = [f for f in fs if f.get("kind") == "predication"]
    if preds:
        rank = {"operation": 0, "relation": 1, "exist": 2, "be": 3}
        return sorted(preds, key=lambda f: rank.get(f["event"], 4))[0]
    return fr


def _main_frame_verbs(frames, trees):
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
        # "Tell me who gave...", "Do you know where Jo put the keys?"
        if r.lemma.lower() in ("tell", "know", "wonder", "ask", "remember", "say", "find", "show", "explain", "guess",
                               "think", "believe", "figure", "learn", "see", "check", "determine", "work"):
            cc = [c for c in T.children(r.i) if c.deprel in ("ccomp", "xcomp") and c.i in by_i]
            if cc:
                return by_i[cc[0].i]
        for _ in range(4):
            # cleft "It was Jo who gave...": follow the relative clause
            if cur.i not in by_i or cur.lemma.lower() in ("be",):
                rc = [c for c in T.children(cur.i) if c.deprel in ("acl:relcl", "advcl", "advcl:relcl", "ccomp", "csubj", "xcomp")]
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
            if f and cur is not r and r.upos in ("NOUN", "PROPN") and T.child(r.i, "cop") is not None and T.child(r.i, "case") is not None:
                # "It was on Sunday that Raj flew a kite": the focused phrase is a role of the clause
                cs = T.child(r.i, "case").form.lower()
                g = generic_role("pp:" + cs, T, r.i, f["pred"])
                if g and g not in f["roles"]:
                    f = dict(f); f["roles"] = dict(f["roles"]); f["roles"][g] = mention(T, r.i)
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
    ev = fr["event"] if with_event == "fine" else (coarse_event(fr["event"]) if with_event else "")
    return (ev, roles, nums, fr["neg"])
