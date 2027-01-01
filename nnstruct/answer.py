"""Answer types for frame fillers and for what a question asks.

filler_type(T, f) -> PERSON | ORG | PLACE | DATE | NUMBER | MONEY | DURATION | MEASURE | THING | NAME
asks(frame, T)    -> {"role", "type", "lat", "unit"} for the wh-filler of a question frame, else None

Types come from the token (pronouns, numbers, units) and WordNet's lexicographer class of the head
(noun.person, noun.location, noun.time, noun.group ...). A capitalised name WordNet doesn't know is
NAME: it could be a person, a place or an organisation, so a consumer should treat it as compatible
with all three.
"""
from . import wordnet as wn

PERSON_PRON = {"i", "you", "he", "she", "we", "they", "me", "him", "her", "us", "them", "who", "whom", "someone",
               "somebody", "everyone", "everybody", "anyone", "nobody", "himself", "herself", "myself", "yourself"}
LEX_TYPE = {"noun.person": "PERSON", "noun.location": "PLACE", "noun.time": "DATE", "noun.group": "ORG",
            "noun.quantity": "MEASURE", "noun.object": "PLACE", "noun.communication": "THING",
            "noun.artifact": "THING", "noun.food": "THING", "noun.animal": "THING", "noun.plant": "THING",
            "noun.event": "THING", "noun.act": "THING", "noun.possession": "MONEY", "noun.substance": "THING",
            "noun.body": "THING", "noun.cognition": "THING", "noun.attribute": "THING", "noun.state": "THING"}


def _lex_type(lemma, propn):
    l = lemma.lower().replace(" ", "_")
    cats = wn.categories(l)
    if "person" in cats:
        return "PERSON"
    if "organization" in cats:
        return "ORG"
    if "location" in cats:
        return "PLACE"
    if cats & {"time", "day", "timeunit"}:
        return "DATE"
    ln = wn.lexname(l, "n")
    if ln == "noun.object" and not propn:
        return "THING"
    return LEX_TYPE.get(ln) or ("NAME" if propn else "THING")


def filler_type(T, f):
    if not f:
        return None
    kind = f.get("kind")
    if kind == "money":
        return "MONEY"
    if kind == "duration" and f.get("num") is not None:
        return "DURATION"
    if kind == "measure" and f.get("num") is not None:
        return "MEASURE"
    h = str(f.get("head") or "")
    low = h.lower()
    if f.get("pron") in PERSON_PRON or low in PERSON_PRON:
        return "PERSON"
    if f.get("pron") in ("it", "its", "them", "they") and f.get("upos") == "PRON":
        return "THING"
    up = f.get("upos")
    if up == "NUM" or low.replace(".", "", 1).isdigit():
        if len(low) == 4 and low.isdigit() and 1000 <= int(low) <= 2100:
            return "DATE"
        return "NUMBER"
    if up == "PROPN" or (h[:1].isupper() and up != "PRON"):
        return _lex_type(low, True)
    if up in ("NOUN", "X", None):
        return _lex_type(low, False)
    if up == "ADV":
        if low in ("yesterday", "today", "tomorrow", "tonight", "now", "then", "recently", "earlier", "later"):
            return "DATE"
        if low in ("here", "there", "home", "abroad", "downtown", "upstairs", "downstairs"):
            return "PLACE"
    return "THING"


REL_TYPE = {}
for _w in ("capital", "birthplace", "location", "headquarters", "home", "origin", "source"):
    REL_TYPE[_w] = "PLACE"
for _w in ("author", "writer", "president", "leader", "king", "queen", "mother", "father", "son", "daughter", "wife",
           "husband", "brother", "sister", "owner", "founder", "inventor", "director", "composer", "painter", "creator",
           "head", "mayor", "ceo", "chairman", "winner", "champion", "member"):
    REL_TYPE[_w] = "PERSON"
for _w in ("population", "height", "length", "width", "age", "weight", "size", "area", "speed", "distance", "depth",
           "temperature", "number", "total", "sum", "value", "square", "answer", "result"):
    REL_TYPE[_w] = "NUMBER"
for _w in ("price", "cost"):
    REL_TYPE[_w] = "MONEY"
for _w in ("date", "year"):
    REL_TYPE[_w] = "DATE"
WH_TYPE = {"who": "PERSON", "whom": "PERSON", "whose": "PERSON", "where": "PLACE", "when": "DATE", "why": "REASON",
           "how": "MANNER", "what": "THING", "which": "THING"}


def asks(fr, T=None):
    """What a question frame asks for: the wh-filler's role, its answer type, the lexical answer
    type word for 'which/what X' ('which river' -> lat river, type PLACE) and the unit for 'how many X'."""
    for r, f in fr["roles"].items():
        if not f or not f.get("wh"):
            continue
        h = str(f.get("head") or "").lower()
        out = {"role": r, "type": None, "lat": None, "unit": None}
        if h in ("much",) or r == "amount":
            out["type"] = "MONEY" if r == "amount" or h == "much" else "NUMBER"
        elif h in ("how long",):
            out["type"] = "DURATION"
        elif h in ("how far",):
            out["type"] = "MEASURE"
        elif h.startswith("how "):
            adj = h[4:]
            out["type"] = "NUMBER"
            out["lat"] = {"old": "age", "tall": "height", "high": "height", "long": "length", "big": "size", "heavy": "weight",
                          "far": "distance", "deep": "depth", "wide": "width", "fast": "speed", "often": "frequency"}.get(adj, adj)
        elif h in WH_TYPE:
            out["type"] = WH_TYPE[h]
            if h in ("what", "which") and r in ("time",):
                out["type"] = "DATE"
            if h in ("what", "which") and r in ("location", "goal", "source"):
                out["type"] = "PLACE"
        else:
            # "which river", "what year", "how many apples": the head noun is the lexical answer type
            out["lat"] = h
            t = _lex_type(h, False)
            if f.get("num") is None and T is not None and f.get("i") and f.get("sent") == T.w[0].sent and any(
                    c.form.lower() in ("many",) for c in T.children(f["i"])):
                out["type"] = "NUMBER"; out["unit"] = h
            elif h in ("year", "day", "date", "month", "century", "decade", "time"):
                out["type"] = "DATE"
            else:
                out["type"] = t if t not in ("THING",) or r not in ("location", "goal") else "PLACE"
        if fr.get("event") == "operation" and r == "value":
            out["type"] = "NUMBER"; out["lat"] = fr["pred"]
            return out
        if fr.get("event") == "relation" and r == "attribute":
            out["lat"] = fr["pred"]
            out["type"] = REL_TYPE.get(fr["pred"]) or _lex_type(fr["pred"], False)
            return out
        if fr.get("event") == "be" and r == "attribute" and "theme" in fr["roles"]:
            # "What is the capital of France?": the subject names what is asked for
            lat = str(fr["roles"]["theme"].get("head") or "").lower()
            out["lat"] = lat
            t = _lex_type(lat, False)
            out["type"] = "THING" if t in ("MONEY",) else t
        if fr.get("wh_count"):
            out["type"] = "NUMBER"
        return out
    return None
