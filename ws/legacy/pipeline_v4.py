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

HERE = Path(__file__).resolve().parent.parent.parent   # the repository root (this copy lives in ws/legacy)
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

FIELD_WORDS = {
    "name": ["name", "called"], "age": ["age", "old"], "home": ["city", "home", "live", "town", "hometown"],
    "origin": ["from", "origin", "born"], "work": ["job", "work", "occupation", "profession", "career"],
    "birthday": ["birthday", "birth"],
}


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

    def tool_field(self, s):
        low = s.lower()
        best = None
        for k, v in self.tool.items():
            key = k.replace("_", " ").lower()
            if re.search(r"\b" + re.escape(key) + r"\b", low) or any(re.search(r"\b" + re.escape(p) + r"\b", low) for p in key.split() if len(p) > 3):
                if best is None or len(key) > len(best[0]):
                    best = (key, v)
        return best[1] if best else None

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

    def literal(self, s):
        m = re.search(r"['\"‘“]([^'\"’”]+)['\"’”]", s)
        if m:
            return m.group(1)
        m = re.search(r"\bthe word (?!for\b)([A-Za-z]+)", s)
        if m:
            return m.group(1)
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

    def dates(self, s):
        low = s.lower()
        bd = self.facts.get("birthday")
        yr = re.search(r"\bin (\d{4})\b", low)
        ds = [m for m in re.finditer(r"\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?" + MON + r",?\s*(?:\d{4})?|" + MON + r"\s+\d{1,2}(?!\d)(?:st|nd|rd|th)?,?\s*(?:\d{4})?", low)]
        pts = [parse_date(m.group(0)) for m in ds]
        if bd and re.search(r"\bmy birthday\b", low):
            pts.append(parse_date(bd, int(yr.group(1)) if yr else None))
        pts = [p for p in pts if p is not None]
        if re.search(r"\bhow many days\b|\bcount the days\b|\bdays (?:are there )?(?:from|between|until)\b", low) and len(pts) >= 2:
            a, b = pts[0], pts[1]
            if isinstance(a, tuple) and isinstance(b, date):
                a = date(b.year, *a)
            if isinstance(b, tuple) and isinstance(a, date):
                b = date(a.year, *b)
            if isinstance(a, date) and isinstance(b, date):
                return abs((b - a).days)
        if pts and re.search(r"\b(?:day of the week|weekday|what day)\b", low):
            d = pts[-1]
            if isinstance(d, tuple) and yr:
                d = date(int(yr.group(1)), *d)
            return d if isinstance(d, date) else None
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

    def find(self, s):
        """First argument source that can resolve this step's text."""
        for f in (self.synonym, self.logic, self.dates, self.list_rule, self.story_query, self.memory, self.tool_field, self.literal, self.arithmetic):
            v = f(s)
            if v is not None and v != "":
                return v, f.__name__
        m = re.search(r"\b(-?\d+(?:\.\d+)?)\b", s)
        if m and not re.search(r"\b(?:add|plus|minus|subtract|times|multiply|divide|by|of)\s+-?\d", s, re.I):
            return as_num(m.group(1)), "number"
        return None, None


PREV = r"\b(?:it|that|this|the (?:result|answer|number|total|value|outcome|word|name)|those|them|its|their|his|her|that number|the count)\b"


def split_steps(q):
    # keep commas inside [lists] and numbers like 1,000 from splitting a step
    prot = re.sub(r"\[[^\]]*\]", lambda m: m.group(0).replace(",", "\u0001"), q.strip())
    prot = re.sub(r"(?<=\d),(?=\d{3}\b)", "\u0002", prot)
    parts = re.split(r"(?<=[.?!])\s+|,\s*(?:and\s+)?(?:then\s+)?|\s+(?:and then|then|and)\s+(?=(?:add|subtract|multiply|divide|double|triple|halve|square|cube|count|tell|say|write|spell|reverse|give|take|is|check|find|apply|sum|work out|what|how|turn|convert|put)\b)", prot, flags=re.I)
    return [p.replace("\u0001", ",").replace("\u0002", "").strip() for p in parts if p and p.strip()]


def ops_in(step):
    """Every operation named in a step, left to right, without overlaps (earlier table entries win)."""
    found = []
    for name, pat, f, argt in OPS:
        for m in re.finditer(pat, step, re.I):
            if any(not (m.end() <= a or m.start() >= b) for a, b, *_ in found):
                continue
            found.append((m.start(), m.end(), name, m, f, argt))
    return sorted(found)


def op_of(step):
    o = ops_in(step)
    return (o[0][2], o[0][3], o[0][4], o[0][5]) if o else None


def num_arg(step, m, argt, ctx, stop=None):
    if argt == "char":
        return next((g for g in m.groups() if g), None)
    if argt == "num_in":
        return as_num(m.group(1))
    after = step[m.end():stop]
    lead = re.match(r"\s*(-?\d+(?:\.\d+)?)(?!\s*[-+*/x×]\s*\d)", after)
    if lead:
        return as_num(lead.group(1))
    v = ctx.arithmetic(after) if re.search(r"\d\s*[-+*/]", after) else None
    if v is None:
        mm = re.search(r"-?\d+(?:\.\d+)?|\b(" + "|".join(NUMW) + r")\b", after, re.I)
        if mm:
            v = as_num(mm.group(0))
        elif after.strip():
            src, how = ctx.find(after)
            v = as_num(src) if src is not None and how != "literal" else None
    return v


WHOLE = ("dates", "logic", "list_rule", "synonym", "story_query")
VERDICT = ("multiple", "parity")


def run(question, state, story, tool, demos, text):
    ctx = Ctx(state, story, tool, demos, text)
    cur, trace, verdicts, shown = None, [], [], []
    steps = split_steps(question)
    for si, step in enumerate(steps):
        if si and cur is not None and re.match(r"\s*(?:what|which|who|how)\b", steps[si - 1], re.I) and not isinstance(cur, (int, float)):
            shown.append(show(cur))
        low = step.lower()
        m = re.search(r"\b(?:in )?how many (?:more )?years (?:until|till|before|will (?:it take for )?i|do i have (?:left )?(?:until|before)) (?:i )?(?:turn|be|reach|hit) (\d+)", low)
        if m and "age" in ctx.facts:
            cur = int(m.group(1)) - as_num(ctx.facts["age"])
            trace += [("memory", as_num(ctx.facts["age"])), ("until", cur)]
            continue
        m = re.search(r"\bhow old will i be in (\d+) years\b|\bmy age in (\d+) years\b", low)
        if m and "age" in ctx.facts:
            cur = as_num(ctx.facts["age"]) + int(m.group(1) or m.group(2))
            trace += [("memory", as_num(ctx.facts["age"])), ("future age", cur)]
            continue
        found = ops_in(step)
        # where does this step's value come from?
        whole, whow = ctx.find(step)
        if found:
            first = found[0]
            if first[5] == "num":
                src_text = step[:first[0]]
            else:
                src_text = step[:first[0]] + " " + step[first[1]:]
        else:
            src_text = step
        refers_back = re.search(PREV, src_text, re.I) and cur is not None
        val, how = (None, None) if refers_back or re.fullmatch(r"\W*", src_text) else ctx.find(src_text)
        if whow in WHOLE and (how not in WHOLE or how is None) and not refers_back:
            val, how = whole, whow
        pair = None
        if found and found[0][2] in ("add", "sub", "mul", "div") and cur is None:
            mm = re.match(r"\s*(.+?)\s+(by|to|from|and|with)\s+(.+?)\s*(?:[.?!]|$)", step[found[0][1]:], re.I)
            if mm:
                a, ah = ctx.find(mm.group(1))
                b, bh = ctx.find(mm.group(3))
                if as_num(a) is not None and as_num(b) is not None:
                    pair = (a, b) if found[0][2] in ("mul", "div") else (b, a)
        if pair:
            cur = clean(as_num(pair[0]))
            trace.append(("pair", cur))
            f = found[0][4]
            try:
                cur = clean(f(cur, as_num(pair[1])))
            except (TypeError, ZeroDivisionError):
                return None
            trace.append((found[0][2], cur))
            found = found[1:]
            val = None
        elif val is None and cur is None and found:
            if found[0][5] == "num":
                rest = re.sub(r"-?\d+(?:\.\d+)?", " ", step[found[0][1]:], count=1)
                val, how = ctx.find(rest)
                if how == "number":
                    val, how = None, None
            else:
                val, how = whole, whow
        if pair:
            pass
        elif val is not None and not (cur is not None and how == "number" and found):
            cur = clean(val)
            trace.append((how, cur))
        for k, (a, b, name, mm, f, argt) in enumerate(found):
            stop = found[k + 1][0] if k + 1 < len(found) else None
            arg = num_arg(step, mm, argt, ctx, stop) if argt else None
            if (argt in ("num", "num_in") and arg is None) or cur is None:
                continue
            try:
                out = f(cur, arg)
            except (TypeError, ValueError, ZeroDivisionError):
                out = None
            if out is None:
                continue
            if name in VERDICT:
                if any(v[0] == cur and v[1] == name for v in verdicts):
                    continue
                verdicts.append((cur, name, out, arg))
                trace.append((name, out))
                continue
            cur = clean(out)
            trace.append((name, cur))
    srcs = {"synonym", "logic", "dates", "list_rule", "story_query", "memory", "tool_field", "literal", "arithmetic", "number", "pair"}
    first_src = next((k for k, t in enumerate(trace) if t[0] in srcs), None)
    if cur is None or first_src is None:
        return None
    composed = any(t[0] not in srcs for t in trace[first_src + 1:])
    # a whole-question module answering about the user ("my birthday", "where am I") also combines two modules
    personal = (re.search(r"\b(?:my|i|me|i'm)\b", question, re.I) and trace[first_src][0] in WHOLE + ("pair",)) or trace[first_src][0] == "logic"
    if not (composed or personal):
        return None
    return say(cur, trace, verdicts, shown)


def show(v):
    if isinstance(v, date):
        return v.strftime("%A")
    if isinstance(v, list):
        return "[" + ", ".join(str(x) for x in v) + "]"
    return str(v)


def say(v, trace, verdicts, shown=()):
    parts = list(shown)
    for n, name, out, arg in verdicts:
        if name == "parity":
            parts.append(f"{show(n)} is {out}")
        else:
            parts.append(f"{show(n)} {'is' if out == 'yes' else 'is not'} a multiple of {arg}, so {out}")
    if trace[-1][0] not in VERDICT:
        parts.append(show(v))
    return "; ".join(parts) + "."
