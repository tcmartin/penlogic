"""Glue operations on words, dates and references that the PenLogic grammar lacks (flow.py is at
its byte budget, so new phrase forms live here as workspace operations)."""
import re
from datetime import date, timedelta
from flow import Fail, is_num, letters
from pipeline import words as num_words, as_num, parse_date
from ws.core import op, Grid, Program, kind_of

TRANSFORMS = [
    (r"(?:spelled|spelt|written) out|in words|as (?:a )?words?|in english", "words"),
    (r"backwards?|in reverse|reversed", "reverse"),
    (r"in (?:capital letters|capitals|caps|upper ?case)", "upper"),
    (r"in (?:lower ?case|small letters)", "lower"),
]
TF = "|".join(f"(?:{p})" for p, _ in TRANSFORMS)


def apply(name, v):
    if name == "words":
        if not is_num(v):
            raise Fail("words of non-number")
        return num_words(as_num(v))
    if isinstance(v, (Grid, Program)) or hasattr(v, "raw"):
        raise Fail("not a word")
    if name == "reverse":
        return v[::-1] if isinstance(v, list) else str(v)[::-1].lower()
    return str(v).upper() if name == "upper" else str(v).lower()


@op("words.transform", ins=("text",), out="word",
    cues="write spell give say tell put backwards reverse reversed words word capital capitals letters spelled out")
def transform(ws, phrase):
    """'write X spelled out', 'give X in capital letters as a word', 'X backwards in words'"""
    s = phrase.strip().rstrip("?.!")
    s = re.sub(r"^(?:and |then |now )*(?:please )?(?:write|spell|give|say|tell me|put|express|show)(?: me)?\s+", "", s, flags=re.I)
    names = []
    while True:
        m = re.search(r",?\s*(?:and\s+)?(" + TF + r")\s*$", s, re.I)
        if not m or m.start() == 0:
            break
        low = m.group(1).lower()
        names.insert(0, next(n for p, n in TRANSFORMS if re.fullmatch(p, low)))
        s = s[:m.start()].strip()
    if not names:
        return None
    v = ws.sub(s)
    # a number asked for in letters is written as a word first ("in capital letters as a word")
    if "words" in names:
        names.remove("words")
        names.insert(0, "words")
    for n in names:
        v = apply(n, v)
    return v


@op("date.shift", ins=("text",), out="date",
    cues="days day after before from later earlier week weekday")
def shift(ws, phrase):
    low = phrase.lower().strip()
    m = re.fullmatch(r"(?:the (?:day|date) )?(?:that is |which is )?(.+?) days? (after|before|from|later than|earlier than) (.+)", low)
    if not m:
        return None
    n = m.group(1)
    n = ws.last_num() if re.fullmatch(r"that many|so many|this many", n) else as_num(ws.sub(phrase[m.start(1):m.end(1)]))
    d = ws.sub(phrase[m.start(3):m.end(3)])
    if not isinstance(d, date) or n is None:
        raise Fail("not a date shift")
    return d + timedelta(days=int(n)) * (-1 if m.group(2).startswith(("before", "earlier")) else 1)


REFS = {"colour": "word", "color": "word", "class": "word", "label": "word", "shape": "word", "word": "word",
        "grid": "grid", "output": None, "function": "program", "program": "program", "code": "program",
        "number": "number", "digit": "number", "answer": None, "result": None, "value": None, "product": "number",
        "list": "list"}


@op("ref.last", ins=("text",), out="any", cues="that the this it colour color class label grid function program code result answer")
def ref(ws, phrase):
    m = re.fullmatch(r"(?:the|that|this|its|the same|the resulting) (" + "|".join(REFS) + r")", phrase.lower().strip())
    if not m:
        return None
    k = REFS[m.group(1)]
    for v in reversed(ws.flow.hist):
        if k is None or kind_of(v) == k:
            return v
    if k == "program" and "program" in ws.cache and ws.cache["program"]:
        return ws.cache["program"]
    raise Fail("nothing to refer to")


@op("math.variable", ins=("text",), out="number", cues="x y n")
def variable(ws, phrase):
    m = re.fullmatch(r"(?:the value of |the solution |the answer )?([a-z])", phrase.lower().strip())
    if m and m.group(1) in ws.names:
        return ws.names[m.group(1)]
    return None


@op("number.digits", ins=("text",), out="word", cues="digits digit of number")
def digits(ws, phrase):
    m = re.fullmatch(r"(?:the |its |all the )?digits (?:of|in) (.+)", phrase.lower().strip())
    if not m:
        return None
    v = ws.sub(phrase.strip()[m.start(1):])
    if not is_num(v):
        raise Fail("digits of non-number")
    return str(as_num(v))
