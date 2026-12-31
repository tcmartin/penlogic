"""General multi-step requests: split into steps, map each step to an operation, resolve its
argument from any module (memory, story, tools, lists, dates, logic, words) or from the previous
result, and run the steps in order on one running value.

Operations and argument sources are small vocabularies with synonyms; unknown verbs fall back to
the models' word neighbours (weights-neighbors.json), so new phrasings can still map.
"""

import json, re
from datetime import date
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).parent
NUMW = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
MONTHS = {m: i + 1 for i, m in enumerate("january february march april may june july august september october november december".split())}
MON = r"(january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\w*\.?"


def words(n):
    n = int(n)
    if n < 0:
        return "minus " + words(-n)
    if n < 20:
        return NUMW[n]
    if n < 100:
        return TENS[n // 10] + ("-" + NUMW[n % 10] if n % 10 else "")
    if n < 1000:
        return NUMW[n // 100] + " hundred" + (" and " + words(n % 100) if n % 100 else "")
    if n < 1_000_000:
        return words(n // 1000) + " thousand" + (" " + words(n % 1000) if n % 1000 else "")
    return str(n)


def as_num(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return v
    if isinstance(v, str):
        s = v.strip().lower().replace(",", "")
        if re.fullmatch(r"-?\d+(?:\.\d+)?", s):
            f = float(s)
            return int(f) if f == int(f) else f
        if s in NUMW:
            return NUMW.index(s)
        m = re.match(r"(\d+)", s)
        if m and re.fullmatch(r"\d+ (?:years? old|days?|objects?|people)", s):
            return int(m.group(1))
    if isinstance(v, list) and len(v) == 1:
        return as_num(v[0])
    return None


def clean(x):
    if isinstance(x, float) and x == int(x):
        return int(x)
    return x


def parse_date(s, year=None):
    s = s.lower()
    m = re.search(r"(?<!\d\s)" + MON + r"\s+(\d{1,2})(?!\d)(?:st|nd|rd|th)?,?\s*(\d{4})?", s)
    m2 = re.search(r"(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?" + MON + r",?\s*(\d{4})?", s)
    if m2 and (not m or m2.start() < m.start()):
        m = None
    if m:
        mon, d, y = m.group(1), int(m.group(2)), m.group(3)
    else:
        m = re.search(r"(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?" + MON + r",?\s*(\d{4})?", s)
        if not m:
            return None
        d, mon, y = int(m.group(1)), m.group(2), m.group(3)
    mon = next(v for k, v in MONTHS.items() if k.startswith(mon[:3]))
    y = int(y) if y else year
    if y is None:
        return (mon, d)
    try:
        return date(y, mon, d)
    except ValueError:
        return None


@lru_cache(None)
def neighbors():
    p = HERE / "weights-neighbors.json"
    return {w: [v for v, _ in ns[:12]] for w, ns in json.loads(p.read_text()).items()} if p.exists() else {}


# ------------------------------------------------------------------ argument sources

class Ctx:
    def __init__(self, state, story, tool, demos, text):
        self.facts = state.get("facts", {})
        self.story = story
        self.tool = tool or {}
        self.demos = demos
        self.text = text

    # memory: "my name", "the place I'm from", "my favourite word"
    def memory(self, s):
        f, low = self.facts, s.lower()
        m = re.search(r"\bmy (?:favou?rite|fave) (\w+)", low)
        if m and m.group(1) in f.get("favorite", {}):
            v = f["favorite"][m.group(1)]
            return as_num(v) if as_num(v) is not None else v
        if re.search(r"\b(?:i'?m|i am) from\b|\bplace i'?m from\b|\bwhere i(?:'m| am| come) from\b|\bmy (?:hometown|origin)\b", low) and "origin" in f:
            return f["origin"]
        if re.search(r"\bmy (?:city|town|home)\b|\bwhere i live\b|\b(?:city|town|place) i live\b", low) and "home" in f:
            return f["home"]
        if re.search(r"\bmy (?:job|work|occupation|profession|career)\b", low) and "work" in f:
            return re.sub(r"^(?:as|at) (?:an? )?", "", f["work"])
        if re.search(r"\bmy birthday\b|\bmy birth ?date\b|\bi was born\b", low) and "birthday" in f:
            return f["birthday"]
        if re.search(r"\bmy age\b|\bhow old i am\b|\bi am\b.*\bold\b", low) and "age" in f:
            return as_num(f["age"])
        if re.search(r"\bmy name\b|\bwhat i'?m called\b", low) and "name" in f:
            return f["name"]
        return None

    def story_query(self, s):
        if not self.story:
            return None
        from events import reason
        low = s.lower()
        if self.facts.get("name"):
            low = re.sub(r"\b(?:am i|i am|i'm)\b", "is " + self.facts["name"].lower(), low)
            low = re.sub(r"\b(?:i|me)\b", self.facts["name"].lower(), low)
        people = sorted({w for line in self.story for w in re.findall(r"\b([A-Z][a-z]+)\b", line)} - {"The", "Then", "After", "Afterwards", "Mary's"})
        ask = lambda q: reason(" ".join(self.story + [q]))[0]
        m = re.search(r"\bwho (?:has|is holding|holds|is carrying|ended up with|ends up with|got|is left with) (?:the )?(\w+)", low)
        if m:
            obj = m.group(1)
            for p in people:
                a = ask(f"What is {p} carrying?")
                if a and obj in a.split(","):
                    return p
            return None
        m = re.search(r"\bhow many (?:objects|things|items) (?:is|does) (\w+) (?:carrying|holding|have|carry|hold)", low)
        if m:
            a = ask(f"How many objects is {m.group(1).capitalize()} carrying?")
            return as_num(a)
        m = re.search(r"\bwhat (?:is|does) (\w+) (?:carrying|holding|have|carry|hold)", low)
        if m:
            return ask(f"What is {m.group(1).capitalize()} carrying?")
        m = re.search(r"\bhow many (?:people|persons) (?:are )?(?:in|at) (?:the )?(\w+)", low)
        if m:
            return sum(ask(f"Where is {p}?") == m.group(1) for p in people)
        m = re.search(r"\b(?:the )?(?:room|place|location) (?:with|holding|containing) (?:the )?(\w+)|\bwhere(?: is| are)? (?:the )?(\w+)(?: is)?\b|\b(?:room|place|location) (?:where )?(?:the )?(\w+) is\b", low)
        if m:
            who = next(g for g in m.groups() if g)
            if who in ("i", "my", "you"):
                return None
            a = ask(f"Where is the {who}?" if who.islower() and who.capitalize() not in people else f"Where is {who.capitalize()}?")
            return a if a and a != "Unknown" else None
        return None

    def list_rule(self, s):
        if not self.demos:
            return None
        m = re.search(r"\[([\d,\s-]*)\]", s)
        if not m:
            return None
        from fragments import fragmented
        from learned import TEMPLATES
        from induction import run
        prog = fragmented(tuple(self.demos), TEMPLATES, 6)
        if prog:
            out = run(prog, tuple(int(t) for t in re.findall(r"-?\d+", m.group(1))))
            return list(out) if out is not None else None
        import recurrence
        rule = recurrence.learn(tuple(self.demos))
        return list(recurrence.apply(rule, tuple(int(t) for t in re.findall(r"-?\d+", m.group(1))))) if rule else None

    def arithmetic(self, s):
        for m in re.finditer(r"[(\s]*-?\d+(?:\.\d+)?(?:[\s()]*[-+*/x×][\s(]*-?\d+(?:\.\d+)?[\s)]*)+", s):
            e = m.group(0).replace("x", "*").replace("×", "*").strip()
            if e.count("(") != e.count(")"):
                continue
            try:
                return clean(eval(e, {"__builtins__": {}}))
            except Exception:
                continue
        return None

    def synonym(self, s):
        m = re.search(r"\b(?:synonym|another word|other word|similar word)s? (?:for|of|to) (.+?)(?:[,.?!]|$)", s, re.I)
        if not m:
            return None
        target = m.group(1).strip()
        w = self.memory(target) if target.lower().startswith("my ") else target.strip("'\" ")
        if not isinstance(w, str):
            return None
        w = w.lower().split()[-1]
        ns = neighbors().get(w, [])
        good = [v for v in ns if v[:4] != w[:4] and not re.match(r"(?:un|in|im|dis|non)" + re.escape(w[:4]), v)]
        return good[0] if good else None
