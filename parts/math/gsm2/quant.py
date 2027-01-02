"""Pull quantities out of a GSM8K word problem.

Each quantity keeps its value, where it is (token, sentence), whether it is in the
question sentence, and the words around it. Percentages keep their face value
(25% -> 25, pct=True); the solver decides whether to divide by 100.
"""
import re
from fractions import Fraction

NUM_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90,
}
SCALE_WORDS = {"hundred": 100, "thousand": 1000, "million": 1000000, "billion": 1000000000}
FRACTION_WORDS = {"half": Fraction(1, 2), "halves": Fraction(1, 2), "third": Fraction(1, 3),
                  "thirds": Fraction(1, 3), "fourth": Fraction(1, 4), "fourths": Fraction(1, 4),
                  "quarter": Fraction(1, 4), "quarters": Fraction(1, 4), "fifth": Fraction(1, 5),
                  "fifths": Fraction(1, 5), "sixth": Fraction(1, 6), "sixths": Fraction(1, 6),
                  "seventh": Fraction(1, 7), "sevenths": Fraction(1, 7), "eighth": Fraction(1, 8),
                  "eighths": Fraction(1, 8), "ninth": Fraction(1, 9), "ninths": Fraction(1, 9),
                  "tenth": Fraction(1, 10), "tenths": Fraction(1, 10)}
MULT_WORDS = {"twice": 2, "double": 2, "doubled": 2, "doubles": 2, "triple": 3, "tripled": 3,
              "triples": 3, "thrice": 3, "quadruple": 4, "quadrupled": 4}

TOKEN_RE = re.compile(r"\d+/\d+|\$?\d+(?:,\d\d\d)*(?:\.\d+)?%?|\$?\.\d+%?|[a-z]+(?:[-'][a-z]+)*|[%$?.!,;:]", re.I)


RATE_SLASH = re.compile(r"(\d)\s*/\s*(hour|hr|minute|min|day|week|month|year|night|pound|lb|kg|gallon|mile|person|piece|item|box|bag|pack|unit|foot|ft|yard|meter|liter|ounce|oz|dozen|week|game|session|class|visit|lesson|ticket|load|sq)\b", re.I)


def tokenize(text):
    text = text.replace("’", "'").replace("—", " ").replace("–", " ")
    text = re.sub(r"\b([ap])\.\s?m\.", r"\1m", text, flags=re.I)
    text = re.sub(r"\b(Mr|Mrs|Ms|Dr|St|Jr|Sr|Mt|vs|etc|approx|lbs|oz|ft|hrs|mins|in)\.", r"\1", text)
    text = RATE_SLASH.sub(r"\1 per \2", text)
    text = re.sub(r"\bmph\b", "miles per hour", text, flags=re.I)
    text = re.sub(r"\b(kph|km/h|kmph)\b", "km per hour", text, flags=re.I)
    text = re.sub(r"(\d),(\d\d\d)\b", r"\1\2", text)
    text = re.sub(r"(\d),(\d\d\d)\b", r"\1\2", text)
    text = re.sub(r"(\d)\s*/\s*(\d)", r"\1/\2", text)
    text = re.sub(r"(\d):(\d\d)", r"\1 colon \2", text)
    raw = TOKEN_RE.findall(text)
    out = []
    for t in raw:
        out.append(t)
    return out


def stem(w):
    w = w.lower()
    if w in ("people", "children", "men", "women", "feet", "teeth", "mice", "geese"):
        return {"people": "person", "children": "child", "men": "man", "women": "woman", "feet": "foot",
                "teeth": "tooth", "mice": "mouse", "geese": "goose"}[w]
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith("ves") and w not in ("gloves", "olives", "curves", "waves"):
        return w[:-3] + "f"
    if len(w) > 3 and w.endswith("es") and (w[-3] in "sxz" or w[-4:-2] in ("ch", "sh")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss") and not w.endswith("us"):
        return w[:-1]
    return w


def _num(tok):
    t = tok.replace("$", "").replace(",", "")
    pct = t.endswith("%")
    t = t.rstrip("%")
    try:
        if "/" in t:
            a, b = t.split("/")
            if int(b) == 0:
                return None, False
            return Fraction(int(a), int(b)), pct
        return Fraction(t), pct
    except (ValueError, ZeroDivisionError):
        return None, False


LABELS = {"grade", "room", "level", "chapter", "class", "route", "highway", "apartment", "floor", "lane", "aisle",
          "section", "exit", "bus", "flight", "gate", "unit", "page", "book", "volume", "episode", "season", "game",
          "day", "week", "year", "lesson", "station", "platform", "row", "seat", "number", "no", "interstate"}
ISNUM = re.compile(r"^\$?\d|^\$?\.\d")


def extract(question):
    toks = tokenize(question)
    low = [t.lower() for t in toks]
    sent = []
    s = 0
    for t in toks:
        sent.append(s)
        if t in (".", "?", "!"):
            s += 1
    # the question sentence: last sentence containing '?', else the last sentence
    qs = max((sent[i] for i, t in enumerate(toks) if t == "?"), default=sent[-1] if toks else 0)
    qstart = min((i for i in range(len(toks)) if sent[i] == qs), default=len(toks))
    # a trailing "If ..., how many" clause: question words start the question part
    quants = []
    skip = set()
    n = len(toks)
    for i in range(n):
        if i in skip:
            continue
        t = low[i]
        val, pct, kind = None, False, "num"
        span = [i]
        if ISNUM.match(t):
            val, pct = _num(t)
            if val is None:
                continue
            if "/" in t:
                kind = "frac"
                if quants and quants[-1]["pos"][-1] == i - 1 and quants[-1]["kind"] in ("num", "money", "word") and val < 1:
                    quants[-1]["val"] += val
                    quants[-1]["pos"].append(i)
                    continue
            if toks[i].startswith("$"):
                kind = "money"
            j = i + 1
            if j < n and low[j] in SCALE_WORDS and not pct:
                val *= SCALE_WORDS[low[j]]
                span.append(j)
                j += 1
            if j < n and low[j] in ("percent", "%"):
                pct = True
                span.append(j)
            if j + 1 < n and low[j] == "colon":
                mins, _ = _num(low[j + 1])
                val = val + Fraction(mins or 0) / 60
                span += [j, j + 1]
                kind = "clock"
                if j + 2 < n and low[j + 2] in ("pm", "p") and val < 12:
                    val += 12
        elif t in NUM_WORDS or (("-" in t) and all(p in NUM_WORDS for p in t.split("-"))):
            if "-" in t:
                parts = t.split("-")
                val = Fraction(sum(NUM_WORDS[p] for p in parts))
            else:
                val = Fraction(NUM_WORDS[t])
            kind = "word"
            j = i + 1
            if "-" not in t and j < n and low[j] in NUM_WORDS and NUM_WORDS[low[j]] < 10 and val >= 20:
                val += NUM_WORDS[low[j]]
                span.append(j)
                j += 1
            if j < n and low[j] in SCALE_WORDS:
                val *= SCALE_WORDS[low[j]]
                span.append(j)
                j += 1
            if j < n and low[j] in ("percent", "%"):
                pct = True
                span.append(j)
            elif j < n and low[j] in FRACTION_WORDS and val < 20:
                if not (low[j] in ("half", "halves") and val > 1):  # "two and a half", "three halves"
                    val = val * FRACTION_WORDS[low[j]]
                    span.append(j)
                    kind = "frac"
            elif "-" in t and False:
                pass
            if t == "one" and kind == "word" and ((j < n and low[j] in ("of", "another", "day", "time", "more", "to", "at", "by", "after", "who", "that", "is", "was", "and", ".", ",")) or
                                                  (i > 0 and low[i - 1] in ("each", "every", "any", "no", "which", "the", "this", "that", "another", "someone", "no"))):
                continue
        elif "-" in t and t.split("-")[0] in NUM_WORDS and t.split("-")[-1] not in FRACTION_WORDS and \
                not all(p in NUM_WORDS for p in t.split("-")) and len(t.split("-")) == 2:
            # "two-hour exam", "five-pound bag": a number with its unit
            val = Fraction(NUM_WORDS[t.split("-")[0]])
            kind = "word"
        elif "-" in t and t.split("-")[0] in NUM_WORDS and t.split("-")[1] in FRACTION_WORDS:
            a, b = t.split("-")
            val = NUM_WORDS[a] * FRACTION_WORDS[b]
            kind = "frac"
        elif t in FRACTION_WORDS and t not in ("half", "halves", "quarter", "quarters"):
            if i > 0 and low[i - 1] in ("a", "one", "each", "every"):
                val = FRACTION_WORDS[t]
                kind = "frac"
        elif t in ("half", "quarter"):
            val = FRACTION_WORDS[t]
            kind = "frac"
            # "two and a half" -> fold into the previous quantity
            if i >= 3 and low[i - 1] == "a" and low[i - 2] == "and" and quants and quants[-1]["pos"][-1] == i - 3:
                quants[-1]["val"] += val
                quants[-1]["pos"].append(i)
                continue
            if i >= 1 and low[i - 1] == "and" and False:
                pass
        elif t in MULT_WORDS:
            nxt = low[i + 1] if i + 1 < n else ""
            prv = low[i - 1] if i > 0 else ""
            if prv in ("a", "one", "the", "each", "every") or (t in ("double", "triple") and nxt not in (
                    "the", "that", "this", "what", "as", "his", "her", "their", "its", "my", "your", "our", ".", ",",
                    "it", "them", "him", "in", "to", "every", "each", "and")):
                continue
            val = Fraction(MULT_WORDS[t])
            kind = "mult"
        elif t in ("dozen", "dozens"):
            if quants and quants[-1]["pos"][-1] == i - 1:
                quants[-1]["dozen"] = True
                quants[-1]["val"] *= 12
                quants[-1]["pos"].append(i)
                continue
            if i > 0 and low[i - 1] in ("a", "per", "each", "one"):
                val = Fraction(12)
                kind = "dozen"
            else:
                continue
        elif t in ("pair",) and i > 0 and low[i - 1] in ("a",):
            val = Fraction(2)
            kind = "pair"
        if val is None:
            continue
        # labels, not quantities: "Grade 5", "Room 12", "in 2019"
        if kind in ("num", "word") and i > 0 and toks[i - 1][:1].isupper() and low[i - 1] in LABELS:
            continue
        if kind == "num" and 1900 <= val <= 2100 and val.denominator == 1 and i > 0 and low[i - 1] in ("in", "of", "since", "year", "by", "until", "from", "to", "and"):
            continue
        skip.update(span)
        quants.append({"val": val, "pos": span, "sent": sent[i], "pct": pct, "kind": kind,
                       "inq": sent[i] == qs})
    for idx, q in enumerate(quants):
        q["idx"] = idx
        a, b = q["pos"][0], q["pos"][-1]
        q["left"] = [low[k] for k in range(max(0, a - 5), a)]
        q["right"] = [low[k] for k in range(b + 1, min(n, b + 6))]
    return {"toks": toks, "low": low, "sent": sent, "qs": qs, "qstart": qstart, "quants": quants}


if __name__ == "__main__":
    import sys
    p = extract(sys.argv[1])
    for q in p["quants"]:
        print(float(q["val"]), q["kind"], q["pct"], q.get("dozen"), q["left"][-2:], q["right"][:3])


# ---------------------------------------------------------------------------
# units

TIME = {"second": "second", "sec": "second", "minute": "minute", "min": "minute", "hour": "hour", "hr": "hour",
        "day": "day", "week": "week", "month": "month", "year": "year", "decade": "decade",
        "weekday": "day", "night": "day", "morning": "day", "evening": "day", "afternoon": "day", "weekend": "weekend"}
LENGTH = {"inch": "inch", "foot": "foot", "ft": "foot", "yard": "yard", "mile": "mile", "meter": "meter",
          "metre": "meter", "centimeter": "cm", "cm": "cm", "kilometer": "km", "km": "km", "millimeter": "mm",
          "mm": "mm", "m": "meter"}
WEIGHT = {"pound": "pound", "lb": "pound", "ounce": "ounce", "oz": "ounce", "gram": "gram", "g": "gram",
          "kilogram": "kg", "kg": "kg", "ton": "ton", "kilo": "kg"}
VOLUME = {"gallon": "gallon", "liter": "liter", "litre": "liter", "quart": "quart", "pint": "pint",
          "milliliter": "ml", "ml": "ml"}
MONEY = {"dollar": "$", "buck": "$", "cent": "cent", "penny": "cent", "pennie": "cent"}
STRICT = {}
for d in (TIME, LENGTH, WEIGHT, VOLUME, MONEY):
    STRICT.update(d)
# conversion constants: (value, numerator unit, denominator unit, both must appear in text)
CONVERSIONS = [(60, "minute", "hour"), (60, "second", "minute"), (24, "hour", "day"), (7, "day", "week"),
               (12, "month", "year"), (52, "week", "year"), (365, "day", "year"), (30, "day", "month"),
               (4, "week", "month"), (100, "cent", "$"), (12, "inch", "foot"), (3, "foot", "yard"),
               (16, "ounce", "pound"), (1000, "gram", "kg"), (1000, "meter", "km"), (100, "cm", "meter"),
               (4, "quart", "gallon"), (1000, "ml", "liter"), (5280, "foot", "mile"), (2000, "pound", "ton"),
               (10, "year", "decade")]

SKIP_ADJ = {"new", "more", "small", "large", "big", "little", "red", "blue", "green", "yellow", "white", "black",
            "different", "other", "extra", "additional", "full", "old", "pink", "purple", "orange", "brown",
            "long", "short", "tall", "high", "wide", "deep", "whole", "same", "empty", "fresh", "free", "used",
            "baby", "large", "medium", "giant", "tiny", "huge", "square", "cubic", "total", "identical", "equal",
            "regular", "special", "favorite", "silver", "gold", "golden", "wooden", "plastic", "glass", "hot",
            "cold", "chocolate", "-", "times", "x", "more", "fewer", "less", "of", "the", "his", "her", "their",
            "its", "my", "your", "our", "these", "those", "such", "dozen", "dozens", "packs", "boxes", "bags",
            "cans", "bottles", "jars", "piles", "sets", "rows", "stacks", "bundles", "pieces", "slices"}
CONTAINER = {"pack", "box", "bag", "can", "bottle", "jar", "pile", "set", "row", "stack", "bundle", "piece",
             "slice", "carton", "case", "crate", "basket", "bucket", "batch", "tray", "bunch", "packet", "roll",
             "sheet", "group", "team", "load", "pair", "cup", "bowl", "plate", "dozen", "container", "sack",
             "barrel", "pot", "box", "shelf", "page", "chapter", "book", "class", "floor", "building", "store"}
FUNC = {"and", "or", "but", "to", "in", "on", "at", "for", "with", "from", "by", "as", "than", "that", "which",
        "who", "is", "are", "was", "were", "be", "has", "have", "had", "will", "would", "can", "could", "if",
        "then", "so", "each", "every", "per", "a", "an", "it", "they", "he", "she", "this", "there", "into",
        "while", "after", "before", "when", "during", "about", "over", "under", "less", "more", "fewer", "times",
        "as", "do", "does", "did", "not", "all", "both", "only", "also", "just", "how", "what", "of", "out",
        "off", "up", "down", "away", "back", "left", "right", "now", "then", "too", "since", "until", "because",
        "already", "still", "yet", "again", "once", "twice", "much", "many", "some", "any", "no", "these",
        "those", "his", "her", "their", "its", "my", "your", "our", "the", "costs", "cost", "weighs", "weigh",
        "long", "old", "tall", "high", "wide", "deep", "away", "apart", "late", "early", "faster", "slower"}
COMPARE_NEXT = {"more", "less", "fewer", "times", "as", "older", "younger", "longer", "shorter", "taller",
                "heavier", "lighter", "faster", "slower", "cheaper", "higher", "lower", "bigger", "smaller",
                "larger", "greater", "farther", "further", "expensive"}


def unit_class(noun):
    if noun is None:
        return None
    if noun == "$":
        return "$"
    s = stem(noun)
    return STRICT.get(s, STRICT.get(noun))


def _noun_after(low, j, n, limit=4):
    """First noun-like word from position j (skip adjectives); returns (noun, index) or (None, j)."""
    k = j
    steps = 0
    while k < n and steps < limit:
        w = low[k]
        if not re.match(r"[a-z]", w):
            return None, k
        if w in FUNC and w not in SKIP_ADJ:
            return None, k
        if w in SKIP_ADJ or w.endswith("-year-old") or w.endswith("-pound") or w.endswith("-ounce") or \
                (w.endswith("ed") and len(w) > 4 and k + 1 < n and re.match(r"[a-z]", low[k + 1]) and low[k + 1] not in FUNC):
            if w in ("dozen", "dozens"):
                pass
            k += 1
            steps += 1
            continue
        if "-" in w:
            parts = w.split("-")
            if parts[-1] in TIME or parts[-1] in LENGTH or stem(parts[-1]) in STRICT:
                return stem(parts[-1]), k
        return stem(w), k
    return None, k


def type_quantities(prob):
    """Give each quantity a unit noun, a strict unit class and an optional 'per' denominator."""
    low, toks, n = prob["low"], prob["toks"], len(prob["low"])
    sent = prob["sent"]
    for q in prob["quants"]:
        a, b = q["pos"][0], q["pos"][-1]
        q["noun"] = None
        q["of_noun"] = None
        q["den"] = None
        if b + 1 < n and low[b + 1] in ("times",) and q["kind"] in ("num", "word"):
            q["kind"] = "mult"
            b += 1
        q["freq"] = None
        if q["kind"] == "mult" and b + 2 < n and low[b + 1] in ("a", "an", "per", "every", "each") and stem(low[b + 2]) in TIME:
            q["kind"] = "freq"
            q["freq"] = TIME[stem(low[b + 2])]
        q["scalar"] = q["pct"] or q["kind"] in ("frac", "mult")
        if q["kind"] == "money" or (a > 0 and low[a - 1] == "$"):
            q["noun"] = "$"
        if q["kind"] == "clock":
            q["noun"] = "oclock"
        if "-" in low[b] and low[b].split("-")[0] in NUM_WORDS and low[b].split("-")[-1] not in NUM_WORDS:
            q["noun"] = stem(low[b].split("-")[-1])
        j = b + 1
        if q["noun"] is None and not q["pct"]:
            noun, k = _noun_after(low, j, n)
            if noun in ("dollar", "buck"):
                noun = "$"
            if noun is not None:
                q["noun"] = noun
                j = k + 1
                if noun in CONTAINER and j + 1 < n and low[j] == "of":
                    of_noun, k2 = _noun_after(low, j + 1, n)
                    q["of_noun"] = of_noun
                    j = k2 + 1
        # "of" after a fraction: half of the X -> scalar
        if q["kind"] in ("frac", "mult") and q["noun"] in (None, "of", "as"):
            q["noun"] = None
        if q["kind"] == "freq":
            q["noun"] = "time"
            q["scalar"] = False
            q["den"] = q["freq"]
            q["cls"] = None
            q["den_cls"] = q["freq"]
            continue
        # rate denominators right after the noun phrase
        rest = low[j:j + 4]
        den = None
        if rest[:1] == ["per"] or rest[:2] in (["for", "each"], ["for", "every"]) or rest[:1] == ["every"] or \
                rest[:1] == ["each"] and len(rest) > 1 and rest[1] not in (".", ",", "?", "and", "for", "of", "to", ";", ":", "!", "if", "but", "so", "at", "in", "on", "with", "from", "while", "when"):
            k = j + (2 if rest[0] == "for" else 1)
            if k < n and ISNUM.match(low[k]):
                k += 1
            dn, k2 = _noun_after(low, k, n)
            while dn is not None and k2 + 1 < n and re.match(r"[a-z]", low[k2 + 1]) and low[k2 + 1] not in FUNC:
                dn2, k3 = _noun_after(low, k2 + 1, n, limit=1)
                if dn2 is None:
                    break
                dn, k2 = dn2, k3
            den = dn
        elif rest[:1] in (["a"], ["an"]) and len(rest) > 1 and stem(rest[1]) in STRICT and (q["noun"] in ("$",) or unit_class(q["noun"]) or q["noun"]):
            den = stem(rest[1])
        elif rest[:1] == ["each"] or (rest[:2] == ["apiece", "."]) or rest[:1] == ["apiece"]:
            den = "each"
        if den == "each" or den is None and q["noun"] == "$" and re.search(r"\beach\b", " ".join(low[max(0, a - 8):a])) and \
                any(sent[k] == q["sent"] for k in range(max(0, a - 8), a)):
            # "each X costs $5": the denominator is the counted thing
            den = "item"
        q["den"] = den
        q["cls"] = unit_class(q["noun"])
        q["den_cls"] = unit_class(den) if den not in (None, "item") else None
    # elided units: "she eats three" -> the last counted noun before it
    last = None
    for q in prob["quants"]:
        if q["noun"] is None and not q["scalar"] and q["kind"] not in ("clock",):
            q["elided"] = True
            if last is not None:
                q["noun"], q["cls"] = last
        else:
            q["elided"] = False
            if not q["scalar"] and q["noun"] is not None:
                last = (q["noun"], q["cls"])
    return prob
