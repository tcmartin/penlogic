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
    cues="write spell give say tell put backwards reverse reversed words word capital capitals letters spelled out double triple halve square cube add subtract multiply divide")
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
    try:
        v = ws.sub(s)
    except Fail:
        s = re.sub(r"^(?:(?:and|then|now|so)\s+)+", "", s, flags=re.I)
        if not re.match(r"(?:double|triple|halve|square|cube|reverse|add|subtract|multiply|divide)\b", s, re.I):
            raise
        v, _, verdict = ws.flow.clause1(s)     # "double it, in words": the transform applies to an instruction's result
        if v is None:
            raise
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
    k = re.match(r"(?:what|which) (?:date|day) (?:is|was|will it be|would it be|comes) ", low)
    if k:
        phrase, low = phrase.strip()[k.end():], low[k.end():]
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
    m = re.fullmatch(r"(?:the |its |all the )?digits(?: (?:of|in) (.+))?", phrase.lower().strip())
    if not m:
        return None
    v = ws.sub(phrase.strip()[m.start(1):]) if m.group(1) else ws.last_num()
    if not is_num(v):
        raise Fail("digits of non-number")
    return str(as_num(v))


@op("number.digit_sum", ins=("number",), out="number", cues="add sum digits digit total")
def digit_sum(ws, phrase):
    m = re.fullmatch(r"(?:add|sum|total)(?: up)? (?:the|its|all the|all its) digits(?: together| up)?|(?:the|its) digit sum", phrase.lower().strip())
    if not m:
        return None
    return sum(int(ch) for ch in str(abs(as_num(ws.last_num()))) if ch.isdigit())


@op("number.combine", ins=("number",), out="number", cues="multiply add subtract two answers results numbers both together")
def combine(ws, phrase):
    """'multiply the two answers', 'add both results together': the two newest numbers in the history."""
    m = re.fullmatch(r"(multiply|add|sum|subtract|divide) (?:the |both |these |those |the last )?(?:two )?(?:answers|results|numbers|values)(?: together)?", phrase.lower().strip())
    if not m:
        return None
    nums = [as_num(v) for v in ws.flow.hist if is_num(v)]
    if len(nums) < 2:
        raise Fail("fewer than two numbers")
    a, b = nums[-2], nums[-1]
    return {"multiply": a * b, "add": a + b, "sum": a + b, "subtract": a - b, "divide": a / b if b else None}[m.group(1)]


@op("word.letters", ins=("text",), out="number", cues="many letters characters long length")
def letter_count(ws, phrase):
    m = re.fullmatch(r"how many (?:letters|characters) long is (.+)|how long,? in letters,? is (.+)|"
                     r"(?:the )?(?:number of )?letters (?:long )?(?:in|of) (.+)", phrase.lower().strip())
    if not m:
        return None
    g = next(i for i in (1, 2, 3) if m.group(i))
    return letters(ws.sub(phrase.strip()[m.start(g):m.end(g)]))


@op("compare.count", ins=("text",), out="word", cues="are there is more fewer less than")
def compare_count(ws, phrase):
    """'Are there more than 3 shapes in the image?' -> count with the noun phrase, then compare."""
    m = re.fullmatch(r"(?:are|is) there (more|fewer|less) than (\w+) (.+)|(?:does|do) (.+?) (?:have|contain) (more|fewer|less) than (\w+) (.+)",
                     phrase.lower().strip())
    if not m:
        return None
    if m.group(1):
        cmp, n, what = m.group(1), m.group(2), "how many " + m.group(3) + " are there"
    else:
        cmp, n, what = m.group(5), m.group(6), "how many " + m.group(7) + " are in " + m.group(4)
    k, lim = as_num(ws.sub(what)), as_num(ws.sub(n))
    if k is None or lim is None:
        raise Fail("not a count")
    yes = k > lim if cmp == "more" else k < lim
    return f"{k}, so {'yes' if yes else 'no'}"


@op("word.count_its", ins=("word",), out="number", cues="count its their vowels letters consonants")
def count_its(ws, phrase):
    low = phrase.lower().strip()
    m = (re.fullmatch(r"(?:count |how many )?(?:its|their|the word's|that word's|the) (vowels|letters|consonants)(?: (?:does it|are there) (?:have|contain))?", low)
         or re.fullmatch(r"how many (vowels|letters|consonants) (?:is|are in|in|does) (?:that|it|this|that word|the word|that name|the answer)(?: have| has| contain)?", low))
    if not m:
        return None
    w = ws.flow.last(str)
    if m.group(1) == "letters":
        return letters(w)
    v = sum(ch in "aeiou" for ch in w.lower())
    return v if m.group(1) == "vowels" else letters(w) - v


@op("compare.longer", ins=("text",), out="word", cues="which longer shorter more fewer letters or")
def longer(ws, phrase):
    """'Which has more letters, the label or the word 'telescope'?' -> the one with more letters."""
    m = re.fullmatch(r"which (?:one )?(?:is (longer|shorter)|has (more|fewer|less) letters)[,:]?\s+(.+?)\s+or\s+(.+)", phrase.strip(), re.I)
    if not m:
        return None
    a, b = ws.word_or_value(m.group(3)), ws.word_or_value(m.group(4))
    if not all(isinstance(x, str) for x in (a, b)):
        raise Fail("compare non-words")
    la, lb = letters(a), letters(b)
    if la == lb:
        return f"they are the same length ({la} letters)"
    want_more = (m.group(1) or "").lower() == "longer" or (m.group(2) or "").lower() == "more"
    return a if (la > lb) == want_more else b


@op("compare.letters", ins=("text",), out="word", cues="longer shorter than letters is more fewer")
def longer_than(ws, phrase):
    """'Is the label of this photo longer than 8 letters?'"""
    m = re.fullmatch(r"(?:is|are) (.+?) (longer|shorter) than (\w+)(?: letters| characters)?", phrase.strip(), re.I)
    if not m:
        return None
    w, n = ws.word_or_value(m.group(1)), as_num(ws.sub(m.group(3)))
    if not isinstance(w, str) or n is None:
        raise Fail("not a word length comparison")
    k = letters(w)
    yes = k > n if m.group(2).lower() == "longer" else k < n
    return f"{k} letters, so {'yes' if yes else 'no'}"


DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


@op("weekday.shift", ins=("text",), out="word", cues="day days weekday week will be after from now later ago")
def weekday_shift(ws, phrase):
    """'what day of the week will it be in 10 days' (today from 'if today is Wednesday'), 'N days after Monday'."""
    low = phrase.lower().strip()
    m = re.fullmatch(r"(?:what|which) (?:day(?: of the week)?|weekday) (?:will it be|is it|would it be|will that be|comes|is)"
                     r"(?: (?:in|after) (?P<n>.+?)| (?P<n2>.+?) (?:from now|later|after that|after today|from today)| (?P<n3>.+?) ago)", low)
    m2 = re.fullmatch(r"(?:the )?(?:day|weekday) (?P<n>.+?) (?:after|from) (?P<d>monday|tuesday|wednesday|thursday|friday|saturday|sunday)", low)
    if m2:
        start, ntext, sign = m2.group("d"), m2.group("n"), 1
    elif m:
        start = ws.names.get("today")
        if start is None:
            raise Fail("no today")
        ntext = m.group("n") or m.group("n2") or m.group("n3")
        sign = -1 if m.group("n3") else 1
    else:
        return None
    ntext = re.sub(r"\s*\b(?:days?|of days)\b", "", ntext).strip()
    ntext = re.sub(r"^(?:the number|the count)\s+", "the number ", ntext)
    from ws import chart
    n = chart.resolve(ws, ntext, "number")
    if n is None:
        n = as_num(ws.sub(ntext))
    if n is None:
        raise Fail("no day count")
    return DAYS[(DAYS.index(start) + sign * int(n)) % 7].capitalize()
