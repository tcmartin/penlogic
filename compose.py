"""Cross-module composition: a shared workspace where any module's output can feed any other.

The question is rewritten step by step. A module that can resolve a phrase ("my name",
"the place where Mary is", "17 * 23") replaces it with its value written as «value". Operations
("how many letters are in «Lee»", "«3» plus «40»") then work on those values, whichever module
produced them. Rewriting stops when one value is left or nothing more applies.
"""

import re
from datetime import date

V = r"«([^»]*)»"                    # a resolved value inside the question
NUMW = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
MONTHS = {m: i + 1 for i, m in enumerate("january february march april may june july august september october november december".split())}


def num(v):
    try:
        f = float(v)
        return int(f) if f == int(f) else f
    except ValueError:
        return None


def fmt(x):
    if isinstance(x, float) and x == int(x):
        x = int(x)
    return f"«{x}»"


def parse_list(v):
    return [int(t) for t in re.findall(r"-?\d+", v)] if v.startswith("[") else None


def parse_date(v, year=None):
    m = re.search(r"(january|february|march|april|may|june|july|august|september|october|november|december)\w*\.? (\d{1,2})(?:st|nd|rd|th)?,? ?(\d{4})?", v, re.I)
    if not m:
        return None
    y = int(m.group(3)) if m.group(3) else year
    return date(y, MONTHS[m.group(1).lower()], int(m.group(2))) if y else (MONTHS[m.group(1).lower()], int(m.group(2)))


# ---------------------------------------------------------------- resolvers (phrase -> value)

def resolvers(state, ctx):
    facts = state.get("facts", {})
    fav = facts.get("favorite", {})
    tool = ctx.get("tool", {})
    R = []
    # inline facts: "if I am 40", "if my name is Kai"
    R.append((r"\bif i am (\d+)(?: years old)?", lambda m: (facts.__setitem__("age", f"{m.group(1)} years old"), "")[1]))
    R.append((r"\bmy name\b", lambda m: fmt(facts["name"]) if "name" in facts else None))
    R.append((r"\bmy age\b|\bhow old i am\b", lambda m: fmt(re.match(r"\d+", facts["age"]).group(0)) if "age" in facts else None))
    R.append((r"\b(?:the city|the place|the town) i live in\b|\bwhere i live\b|\bmy (?:city|home(?:town)?)\b", lambda m: fmt(facts["home"]) if "home" in facts else None))
    R.append((r"\bmy birthday\b", lambda m: fmt(facts["birthday"]) if "birthday" in facts else None))
    R.append((r"\bmy favou?rite (\w+(?: \w+)?)\b", lambda m: fmt(fav[m.group(1).lower()]) if m.group(1).lower() in fav else None))
    # story module: "the place where Mary is", "the room Bill is in", "where the apple is"
    def where(m):
        who = m.group(1)
        if not ctx.get("story"):
            return None
        from events import reason
        a, _ = reason(" ".join(ctx["story"] + [f"Where is {who}?"]))
        return fmt(a) if a and a != "Unknown" else None
    R.append((r"\b(?:the (?:place|room|location) where|where) ((?:the )?\w+) is\b", where))
    R.append((r"\bthe (?:place|room|location) ((?:the )?\w+) is (?:in|at)\b", where))
    # tool results: "the temperature" -> value from the last tool call
    for k, v in tool.items():
        if isinstance(v, (int, float, str)) and not isinstance(v, bool):
            R.append((r"\bthe " + re.escape(k.replace("_", " ")) + r"\b", lambda m, v=v: fmt(v)))
    # arithmetic expression written out in digits
    # (whole expression, brackets included, so "(3 + 4) * 6" is never split)
    R.append((r"(?<![«\w])([(\s]*-?\d+(?:\.\d+)?(?:[\s()]*[-+*/x×][\s(]*-?\d+(?:\.\d+)?[\s)]*)+)(?![\w»])", lambda m: arith(m.group(1).strip()) if m.group(1).count("(") == m.group(1).count(")") else None))
    # list rules from the conversation: "the result for [7, 8]"
    R.append((r"\bthe result (?:for|of) (\[[\d,\s]*\])", lambda m: list_result(ctx, m.group(1))))
    # synonyms from the models' word neighbours
    R.append((r"\ba synonym for (\w+)", lambda m: synonym(m.group(1))))
    # plain numbers and quoted/explicit words become values
    R.append((r"\bthe word (?!for\b)(\w+)\b", lambda m: fmt(m.group(1))))
    return R


def arith(expr):
    e = expr.replace("x", "*").replace("×", "*")
    if not re.fullmatch(r"[\d\s+\-*/.()]+", e) or not re.search(r"\d\s*[-+*/]\s*-?\d", e):
        return None
    try:
        return fmt(eval(e, {"__builtins__": {}}))
    except Exception:
        return None


def list_result(ctx, lst):
    pairs = ctx.get("list_demos")
    if not pairs:
        return None
    from fragments import fragmented
    from learned import TEMPLATES
    from induction import run
    prog = fragmented(tuple(pairs), TEMPLATES, 6)
    if not prog:
        return None
    out = run(prog, tuple(int(t) for t in re.findall(r"-?\d+", lst)))
    return fmt("[" + ", ".join(map(str, out)) + "]") if out is not None else None


def synonym(w):
    try:
        from chat import synonym as syn
        s = syn(f"synonym for {w}")
        m = re.search(r'is "(\w+)"', s or "")
        return fmt(m.group(1)) if m else None
    except Exception:
        return None


# ---------------------------------------------------------------- operations on values

def ops():
    O = []
    def letters(v):
        return sum(c.isalpha() for c in v)
    O.append((r"how many letters (?:are |does )?(?:in |there in )?" + V + r"(?: have)?", lambda m: fmt(letters(m.group(1)))))
    O.append((r"(?:the )?number of letters in " + V, lambda m: fmt(letters(m.group(1)))))
    O.append((r"how many vowels (?:are )?in " + V, lambda m: fmt(sum(c in "aeiouAEIOU" for c in m.group(1)))))
    O.append((r"how many (\w)'?s (?:are )?in " + V, lambda m: fmt(m.group(2).lower().count(m.group(1).lower()))))
    O.append((r"count the letter (\w) in (\w+)", lambda m: fmt(m.group(2).lower().count(m.group(1).lower()))))
    O.append((r"(?:spell )?" + V + r",? (?:spelled |spelt |written )?backwards|spell " + V + r" backwards", lambda m: fmt((m.group(1) or m.group(2))[::-1].lower())))
    O.append((r"(?:write )?" + V + r" in (?:capital letters|upper ?case|caps)", lambda m: fmt(m.group(1).upper())))
    O.append((r"the sum of the digits of " + V, lambda m: fmt(sum(int(c) for c in m.group(1) if c.isdigit()))))
    O.append((r"the word for " + V, lambda m: fmt(NUMW[int(m.group(1))]) if num(m.group(1)) is not None and 0 <= num(m.group(1)) < len(NUMW) else None))
    O.append((r"the sum of " + V, lambda m: fmt(sum(parse_list(m.group(1)))) if parse_list(m.group(1)) else None))
    O.append((r"the (?:largest|biggest|maximum) (?:number |value )?in " + V, lambda m: fmt(max(parse_list(m.group(1)))) if parse_list(m.group(1)) else None))
    O.append((r"the (?:smallest|minimum) (?:number |value )?in " + V, lambda m: fmt(min(parse_list(m.group(1)))) if parse_list(m.group(1)) else None))
    # arithmetic on values
    two = lambda f: (lambda m: fmt(f(num(m.group(1)), num(m.group(2)))) if num(m.group(1)) is not None and num(m.group(2)) is not None else None)
    O.append((V + r",? (?:plus|added to) " + V, two(lambda a, b: a + b)))
    O.append((V + r",? (?:plus|added to) (-?\d+)", two(lambda a, b: a + b)))
    O.append((V + r",? (?:minus|less) (-?\d+)", two(lambda a, b: a - b)))
    O.append((V + r",? (?:times|multiplied by) (-?\d+)", two(lambda a, b: a * b)))
    O.append((V + r",? divided by (-?\d+)", two(lambda a, b: a / b if b else None)))
    O.append((r"the (?:result|answer|value) of " + V, lambda m: fmt(m.group(1))))
    # "its" / "it" refer to the last value produced
    O.append((V + r"[^«»]*?\b(?:count its letters|how many letters (?:does it|it) ha\w+|count the letters in it)", lambda m: fmt(sum(c.isalpha() for c in m.group(1)))))
    O.append((V + r"[^«»]*?\b(?:reverse it|spell it backwards)", lambda m: fmt(m.group(1)[::-1].lower())))
    return O


# chained verbs: "Double my age, add 8, then ...", "square it, and subtract 1"
STEP = [
    (r"^double$", lambda x, a: x * 2), (r"^triple$", lambda x, a: x * 3), (r"^halve$", lambda x, a: x / 2),
    (r"^square(?: it)?$", lambda x, a: x * x), (r"^cube(?: it)?$", lambda x, a: x ** 3),
    (r"^add (-?\d+)$", lambda x, a: x + a), (r"^subtract (-?\d+)$", lambda x, a: x - a),
    (r"^(?:multiply|times)(?: it)? by (-?\d+)$", lambda x, a: x * a), (r"^divide(?: it)? by (-?\d+)$", lambda x, a: x / a),
    (r"^(?:and )?multiply by (-?\d+)$", lambda x, a: x * a),
]


def chain(text):
    """'Double «21», add 8, then tell me if the result is a multiple of 10' -> answer."""
    m = re.match(r"^(double|triple|halve|take|square|cube)\s+(?:the )?" + V + r"(.*)$", text, re.I)
    if not m:
        m2 = re.match(r"^" + V + r"\s*(?:,|and|then)\s*(.*)$", text, re.I)
        if not m2 or not re.search(r"\b(add|subtract|multiply|times|divide|square|double)\b", m2.group(2), re.I):
            return None
        m = re.match(r"^(take) " + V + r"(.*)$", "take «" + m2.group(1) + "», " + m2.group(2), re.I)
    x = num(m.group(2))
    if x is None:
        return None
    verb = m.group(1).lower()
    if verb != "take":
        x = {"double": x * 2, "triple": x * 3, "halve": x / 2, "square": x * x, "cube": x ** 3}[verb]
    rest = m.group(3)
    steps = [s.strip() for s in re.split(r",\s*(?:and\s+|then\s+)?|\s+then\s+|\s+and\s+", rest) if s.strip()]
    tail = None
    for s in steps:
        s2 = s.rstrip("?.!").lower()
        for pat, f in STEP:
            mm = re.match(pat, s2)
            if mm:
                x = f(x, num(mm.group(1)) if mm.groups() else None)
                break
        else:
            if tail is not None or not re.search(r"multiple of|even or odd|is it even|is it odd", s2):
                return None
            tail = s2
    x = int(x) if isinstance(x, float) and x == int(x) else x
    if tail:
        mm = re.search(r"multiple of (\d+)", tail)
        if mm:
            return f"The result is {x}, which {'is' if x % int(mm.group(1)) == 0 else 'is not'} a multiple of {mm.group(1)}. So {'yes' if x % int(mm.group(1)) == 0 else 'no'}."
        if re.search(r"even or odd|is it even|is it odd", tail):
            return f"The result is {x}, which is {'even' if x % 2 == 0 else 'odd'}."
    return f"The result is {x}."


def compose(question, state, ctx):
    """Return (answer, steps) if at least two modules contributed, else None."""
    q = question.strip()
    # a bare arithmetic expression belongs to the arithmetic module alone
    if re.fullmatch(r"[\d\s+\-*/x×().^=?]+", q):
        return None
    steps = []
    low = q[0].lower() + q[1:] if q else q
    work = low
    R = resolvers(state, ctx)
    O = ops()
    for _ in range(12):
        changed = False
        for pat, f in R + O:
            m = re.search(pat, work, re.I)
            if not m:
                continue
            out = f(m)
            if out is None:
                continue
            new = work[:m.start()] + out + work[m.end():]
            if new != work:
                steps.append((m.group(0), out))
                work = new
                changed = True
                break
        if not changed:
            break
    # questions about a whole date: weekday or day counts
    ans = dates(q, work, state)
    if ans:
        return ans, steps + [("dates", ans)]
    c = chain(re.sub(r"^(?:please )?", "", work))
    if c and steps:
        return c, steps + [("chain", c)]
    vals = re.findall(V, work)
    # age in N years
    m = re.search(r"how old will i be in (\d+) years", work, re.I)
    if m and "age" in state.get("facts", {}):
        a = int(re.match(r"\d+", state["facts"]["age"]).group(0)) + int(m.group(1))
        return f"You'll be {a}.", steps + [("age", a)]
    # parity question after a value
    if vals and re.search(r"even or odd|is it even|is it odd", work, re.I):
        x = num(vals[-1])
        if x is not None:
            return f"{vals[-1]}, which is {'even' if x % 2 == 0 else 'odd'}.", steps
    if len(steps) >= 2 and vals:
        left = re.sub(V, "", work)
        if len(re.findall(r"[a-z]{4,}", left)) <= 6:
            return f"{vals[-1]}", steps
    return None


def dates(q, work, state):
    low = q.lower()
    m = re.search(r"how many days (?:are there )?(?:from|between) (.+?) (?:to|and) (.+?)\??$", low)
    if m:
        a, b = parse_date(m.group(1)), parse_date(m.group(2))
        if isinstance(a, date) and isinstance(b, date):
            return f"{abs((b - a).days)} days."
    m = re.search(r"what day of the week (?:is|was|will be) (.+?) in (\d{4})", low)
    if m:
        target = m.group(1)
        bd = state.get("facts", {}).get("birthday")
        src = bd if "my birthday" in target and bd else target
        d = parse_date(src, int(m.group(2)))
        if isinstance(d, date):
            return f"{d.strftime('%A')}."
    return None
