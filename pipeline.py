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


# ------------------------------------------------------------------ operations on the running value

def op_letters(v, a=None):
    return sum(c.isalpha() for c in str(v))


def op_count_char(v, c):
    return str(v).lower().count(c.lower())


OPS = [
    # (name, trigger regex, function(value, argument), argument pattern or None)
    ("vowels", r"\bvowels?\b", lambda v, a: sum(c in "aeiou" for c in str(v).lower()), None),
    ("consonants", r"\bconsonants?\b", lambda v, a: sum(c.isalpha() and c not in "aeiou" for c in str(v).lower()), None),
    ("char", r"\b(?:how many|count(?: the)?|number of)\s+(?:the letter\s+)?['\"]?([a-z])['\"]?(?:'s|s)\b|\bletter ['\"]?([a-z])['\"]?\b", lambda v, a: op_count_char(v, a), "char"),
    ("reverse", r"\brevers\w*|\bbackwards?\b", lambda v, a: str(v)[::-1].lower() if isinstance(v, str) else (v[::-1] if isinstance(v, list) else str(v)[::-1]), None),
    ("upper", r"\bcapital\w*|\bupper ?case\b|\bcaps\b|\bshout", lambda v, a: str(v).upper(), None),
    ("lower", r"\blower ?case\b|\bsmall letters\b", lambda v, a: str(v).lower(), None),
    ("word", r"\b(?:as|in) (?:a )?words?\b|\bspell(?: it| that| the (?:result|answer|number))? (?:out )?as a word\b|\bin english\b|\bwritten out\b|\bspelled out\b", lambda v, a: words(as_num(v)) if as_num(v) is not None else None, None),
    ("letters", r"\bletters?\b|\bhow long is\b|\blength\b|\bcharacters?\b", lambda v, a: op_letters(v), None),
    ("digitsum", r"\b(?:digit sum|sum of (?:its |the |his |her |their )?digits|add(?: up)? (?:up )?(?:its |the )?digits|digits? add up)\b", lambda v, a: sum(int(c) for c in str(as_num(v) if as_num(v) is not None else v) if c.isdigit()), None),
    ("sum", r"\b(?:sum|total) of\b|\b(?:add|total) (?:up )?(?:the |all )?(?:results|numbers|values|them|together)\b|\bsum\b", lambda v, a: sum(v) if isinstance(v, list) else None, None),
    ("first", r"\bfirst (?:number|element|item|value|entry|one)\b", lambda v, a: v[0] if isinstance(v, list) and v else None, None),
    ("last", r"\blast (?:number|element|item|value|entry|one)\b", lambda v, a: v[-1] if isinstance(v, list) and v else None, None),
    ("max", r"\b(?:largest|biggest|maximum|highest)\b", lambda v, a: max(v) if isinstance(v, list) else None, None),
    ("min", r"\b(?:smallest|minimum|lowest)\b", lambda v, a: min(v) if isinstance(v, list) else None, None),
    ("multiple", r"\b(?:multiple of|divisible by)\s+(\w+)", lambda v, a: "yes" if as_num(v) % a == 0 else "no", "num_in"),
    ("half", r"\b(?:half|halve\w*|split \w+ (?:\w+ )?in half|divided? (?:it |that )?by (?:two|2))\b", lambda v, a: as_num(v) / 2, None),
    ("double", r"\b(?:double\w*|twice)\b", lambda v, a: as_num(v) * 2, None),
    ("triple", r"\btriple\w*|\bthree times\b", lambda v, a: as_num(v) * 3, None),
    ("square", r"\bsquare\w*\b", lambda v, a: as_num(v) ** 2, None),
    ("cube", r"\bcube\w*\b", lambda v, a: as_num(v) ** 3, None),
    ("add", r"\b(?:add|plus|increase\w* by|more than)\b", lambda v, a: as_num(v) + a, "num"),
    ("sub", r"\b(?:subtract\w*|minus|take away|less|decrease\w* by|reduce\w* by)\b", lambda v, a: as_num(v) - a, "num"),
    ("mul", r"\b(?:multipl(?:y|ied|ying)|times)\b", lambda v, a: as_num(v) * a, "num"),
    ("div", r"\b(?:divid\w*|over|split \w+ into)\b", lambda v, a: as_num(v) / a if a else None, "num"),
    ("parity", r"\beven\b|\bodd\b", lambda v, a: "even" if as_num(v) % 2 == 0 else "odd", None),
    ("weekday", r"\b(?:day of the week|weekday|what day)\b", lambda v, a: v.strftime("%A") if isinstance(v, date) else None, None),
]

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

    def logic(self, s):
        sents = re.findall(r"[A-Z][a-z]+ (?:tells the truth|lies|is a liar|says [A-Z][a-z]+ (?:tells the truth|lies|is a liar|is lying|is honest))", self.text)
        if not sents:
            return None
        facts = {}
        for x in sents:
            m = re.match(r"([A-Z][a-z]+) (tells the truth|lies|is a liar)$", x)
            if m:
                facts[m.group(1)] = m.group(2) == "tells the truth"
        for _ in range(len(sents)):
            for x in sents:
                m = re.match(r"([A-Z][a-z]+) says ([A-Z][a-z]+) (.+)$", x)
                if m and m.group(2) in facts:
                    claim = m.group(3) in ("tells the truth", "is honest")
                    facts[m.group(1)] = facts[m.group(2)] == claim
        low = s.lower()
        m = re.search(r"\b(?:is|does) ([a-z]+) (?:tell(?:ing)? the truth|lying|lie|honest)", low)
        if m and m.group(1).capitalize() in facts:
            t = facts[m.group(1).capitalize()]
            return "yes" if t == bool(re.search(r"truth|honest", low)) else "no"
        if re.search(r"\b(?:whoever|the one|the person|who) (?:is )?(?:lying|lies|the liar)\b|\bliar'?s? name\b", low):
            liars = [p for p, t in facts.items() if not t]
            return liars[0] if len(liars) == 1 else None
        if re.search(r"\b(?:whoever|the one|the person|who) (?:is )?(?:telling the truth|tells the truth|honest)\b", low):
            honest = [p for p, t in facts.items() if t]
            return honest[0] if len(honest) == 1 else None
        return None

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
