"""Multi-skill requests as a tiny grammar over values.

Each clause of a request must match a known form (a question, an instruction or a yes/no check),
and every noun phrase inside it must resolve to a value: from memory, the story, a tool result, a
learned list rule, a date, a logic puzzle, a choice between options, or a reference back to an
earlier answer ("that place", "the count", "it"). Phrases nest: "subtract the number of vowels in
my name" evaluates its own noun phrase. If any clause or phrase fails to parse, the whole request
is declined, so the module answers only what it fully understood.
"""

import re
from datetime import date

import asks

from pipeline import Ctx, words, as_num, clean, parse_date, neighbors, NUMW, MON


NEG = ("hate", "dislike", "detest", "loathe", "can't stand", "cannot stand", "don't like")
POS = ("like", "love", "enjoy", "adore", "prefer")


class Fail(Exception):
    pass


NUMWORD = {w: i for i, w in enumerate(NUMW)}
NUMWORD.update({"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "a hundred": 100, "one hundred": 100})

REFTYPE = {
    "place": str, "room": str, "location": str, "weekday": str, "day": str, "word": str, "name": str,
    "synonym": str, "one": None, "answer": None, "result": None, "value": None, "outcome": None,
    "number": "num", "count": "num", "total": "num", "sum": "num", "figure": "num", "amount": "num",
    "product": "num", "difference": "num", "list": list, "nickname": str, "letters": None,
    "cube": "num", "square": "num", "double": "num", "half": "num", "quotient": "num", "remainder": "num",
}
TOOLFRAME = set("the a an of in on at for from that this its it their they them value field count number tool result returned reported gave give gives says said "
                "shows there is are was were does did do have has i me my how many much what which whose with inside into is to by".split())
FILLER = {"the", "my", "a", "an", "of", "in", "on", "at", "for", "from", "that", "this", "its", "their", "his", "her", "s", "trip", "order", "result", "tool", "now", "current", "currently", "right", "home", "city", "value", "field"}
REF = (r"(?:it|that|this|them|those|the (?:resulting|new|final) (?:list|number|word|value)|"
       r"(?:the|that|this|the same) (?:" + "|".join(REFTYPE) + r")|the result(?:ing list)?)")
POSS = r"(?:its|their|his|her|that word's|that name's|that place's|the word's|the name's)"


def is_num(v):
    return as_num(v) is not None and not isinstance(v, (list, date, dict))


def show(v):
    if isinstance(v, date):
        return v.strftime("%A, %B %-d, %Y")
    if isinstance(v, list):
        return "[" + ", ".join(show(x) for x in v) + "]"
    if isinstance(v, float):
        v = clean(v)
        return f"{v:g}" if isinstance(v, float) else str(v)
    return str(v)


def letters(v):
    if isinstance(v, (list, dict, date)):
        raise Fail("letters of non-word")
    return sum(c.isalpha() for c in str(v))


class Flow:
    def __init__(self, state, story, tool, demos, text):
        self.c = Ctx(state, story, tool, demos, text)
        self.facts = state.get("facts", {})
        self.tool = tool or {}
        self.tool_name = (state.get("last_tool") or "")
        self.hist = []          # values produced so far, newest last
        self.used = set()       # indices of values a later clause consumed
        self.depth = 0
        self.text = text

    # ---------------------------------------------------------------- references
    def last(self, kind=None):
        for i in range(len(self.hist) - 1, -1, -1):
            v = self.hist[i]
            if kind == "num" and is_num(v):
                v = as_num(v)
            elif kind is date and isinstance(v, (date, tuple)):
                pass
            elif not (kind is None or kind is str and isinstance(v, str) and not re.fullmatch(r"-?\d+(?:\.\d+)?", v.strip())
                      or kind is list and isinstance(v, list)):
                continue
            self.used.add(i)
            return v
        raise Fail("no earlier value")

    def ref(self, s):
        m = re.fullmatch(REF, s)
        if not m:
            return None
        noun = s.split()[-1]
        return self.last(REFTYPE.get(noun) if noun in REFTYPE else None)

    # ---------------------------------------------------------------- noun phrases
    def np(self, s):
        s = s.strip().strip("?.!,;:").strip()
        s = re.sub(r"^(?:the value of|the answer to|exactly)\s+", "", s, flags=re.I)
        s = re.sub(r"[,\s]+(?:now|right now|for me|please|then|again|instead|at the moment|currently)$", "", s, flags=re.I)
        s = re.sub(r"^(?:the result of|the answer to|the value of|the outcome of)\s+(?=.*[\d\[])", "", s, flags=re.I)
        if not s:
            raise Fail("empty phrase")
        if self.depth < 2 and not re.fullmatch(r"['\"].*['\"]|[-\d., \[\]]+", s):    # skill phrases nested inside this one
            self.depth += 1
            try:
                t = self.reduce(s)
            finally:
                self.depth -= 1
            if t != s:
                return self.np(t)
        low = s.lower()
        if re.fullmatch(r"(?:the|that) (?:sum|total)", low):
            v = self.last()
            return sum(v) if isinstance(v, list) else self.last("num")
        if re.fullmatch(r"what (?:you|we) (?:get|got|have|end up with)|what(?: is|'s) left|(?:the )?result|what number (?:is that|you get|do you get)|that number", low):
            return self.last()
        m = re.fullmatch(r"(?:the )?number (\d+)", low)
        if m:
            return int(m.group(1))
        if asks.wnum(low) is not None and not low.isdigit():
            return asks.wnum(low)
        r = self.ref(low)
        if r is not None:
            return r
        if re.fullmatch(r"(?:that|the|this) (?:day|weekday|word|place|room|location|city|person)'s name|(?:that|this) (?:day|weekday|word|city)", low):
            return self.last(str)
        m = re.fullmatch(r"['\"‘“]([^'\"’”]+)['\"’”]", s)
        if m:
            return m.group(1)
        m = re.fullmatch(r"(?:the )?(?:word|name) ['\"‘“]?([A-Za-z]+)['\"’”]?", s)
        if m and m.group(1).lower() not in ("i", "that", "it"):
            return m.group(1)
        if re.fullmatch(r"-?\d+(?:\.\d+)?", low.replace(",", "")):
            return as_num(low.replace(",", ""))
        if low in NUMWORD:
            return NUMWORD[low]
        m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", low)
        if m:
            return date(*map(int, m.groups()))
        if re.fullmatch(r"[\d\s+\-*/x×().]+", low) and re.search(r"\d\s*[-+*/x×]\s*[\d(]", low):
            v = self.c.arithmetic(low)
            if v is None:
                raise Fail("bad arithmetic")
            return v
        m = re.fullmatch(r"(?:the list )?\[(.*)\]", s)
        if m:
            return [as_num(self.np(x)) for x in m.group(1).split(",") if x.strip()] if m.group(1).strip() else []
        m = re.fullmatch(r"(.+?) (?:comes? (?:round|around|up) )?in (\d{4})", low)
        if m and not re.match(r"\d", m.group(1)):
            try:
                v = self.last(date) if re.fullmatch(r"(?:it|that(?: day| date)?|then|the same day|that birthday)", m.group(1)) else self.np(s[:m.end(1)])
            except Fail:
                v = None
            if isinstance(v, (date, tuple)):
                return date(int(m.group(2)), v.month, v.day) if isinstance(v, date) else date(int(m.group(2)), *v)
        if re.fullmatch(r"then|that (?:day|date)", low):
            return self.last(date)
        low = re.sub(r"^the (?=\d)", "", low)
        if re.fullmatch(r"(?:" + MON + r"\s+\d{1,2}(?:st|nd|rd|th)?,?\s*\d{4}|\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?" + MON + r",?\s*\d{4})", low):
            d = parse_date(low)
            if isinstance(d, date):
                return d
        m = re.fullmatch(r"(?:the )?word for (.+)", low)
        if m:
            v = self.np(s[m.start(1):])
            if not is_num(v):
                raise Fail("word for non-number")
            return words(as_num(v))
        m = re.fullmatch(r"(?:the )?name of (.+)", low)
        if m:
            return self.np(s[m.start(1):])
        m = re.fullmatch(r"(?:a |the |another )?(?:synonym|word that means|other word) (?:for|of) (.+)", low)
        if m:
            t = self.word_np(s[m.start(1):])
            syn = self.c.synonym(f"synonym for {t}")
            if not syn:
                raise Fail("no synonym")
            return syn
        if re.fullmatch(r"(?:their|his|her|its) name|(?:that|the) (?:person|one)", low):
            return self.last(str)
        m = re.fullmatch(r"(?:its|their|the|that list's) (first|last|largest|biggest|smallest|highest|lowest) (?:number|element|item|value|entry)", low)
        if m:
            lst = self.last(list)
            return {"first": lst[0], "last": lst[-1]}.get(m.group(1), max(lst) if m.group(1) in ("largest", "biggest", "highest") else min(lst))
        if re.fullmatch(r"(?:the |its |that )?digit sum|the sum of (?:its|the|their) digits", low):
            return sum(int(ch) for ch in show(self.last("num")) if ch.isdigit())
        m = re.fullmatch(r"(.+?)\s*\((.+)\)", s)
        if m:
            try:
                return self.np(m.group(2))
            except Fail:
                pass
        for f in (self.memory, self.unary, self.listrule, self.toolref, self.logicref, self.binary):
            v = f(s, low)
            if v is not None:
                return v
        raise Fail(f"unknown phrase: {s}")

    def memory(self, s, low):
        f = self.facts
        def need(k):
            if k not in f:
                raise Fail(f"no memory of {k}")
            return f[k]
        if re.fullmatch(r"my name|what i'?m called", low):
            return need("name")
        if re.fullmatch(r"my age|how old i am|my current age", low):
            return as_num(need("age"))
        if re.fullmatch(r"(?:the )?(?:place|city|town|country) i'?m (?:originally )?from|where i'?m (?:originally )?from|where i come from|my (?:hometown|home town|birthplace)", low):
            return need("origin")
        if re.fullmatch(r"(?:the )?(?:place|city|town) (?:where )?i (?:live|reside)(?: in)?(?: now)?|where i live|my (?:city|town|home)", low):
            return need("home")
        if re.fullmatch(r"my (?:job|work|occupation|profession|career)", low):
            return re.sub(r"^(?:as|at) (?:an? )?", "", need("work"))
        m = re.fullmatch(r"my birthday(?: in (\d{4}))?", low)
        if m:
            d = parse_date(need("birthday"), int(m.group(1)) if m.group(1) else None)
            return d if d is not None else need("birthday")
        m = re.fullmatch(r"my (?:favou?rite|fave) (\w+(?: \w+)?)|(?:the )?(word|food|animal|colou?r|number) (?:that )?i (?:like|love|prefer|adore)", low)
        if m and (m.group(1) or asks.kind(m.group(2)) in f.get("favorite", {})):
            fav = f.get("favorite", {})
            k = asks.kind(m.group(1) or m.group(2))
            if k not in fav:
                raise Fail("no such favourite")
            v = fav[k]
            n = asks.wnum(v)
            return n if n is not None else as_num(v) if is_num(v) else v
        m = re.fullmatch(r"(?:the )?(?:word|thing|food|one|drink|sport|animal|colou?r) (?:that )?i (like|love|enjoy|hate|dislike|prefer|adore|detest|loathe|can't stand|cannot stand|don't like)", low)
        if m:
            tastes = f.get("taste", [])
            want = m.group(1)
            for k, v in reversed(tastes):
                if k == want or (want in NEG and k in NEG) or (want in POS and k in POS):
                    w = v[-1] if isinstance(v, list) else v
                    return re.sub(r"^the word ", "", w)
            raise Fail("no such taste")
        return None

    def unary(self, s, low):
        X = r"(.+)"
        tries = [
            (r"(?:the )?(?:number|count) of (?:letters|characters) (?:in|of) " + X + "|(?:the )?letters in " + X + "|(?:the )?(?:length|letter count) of " + X, lambda v: len(v) if isinstance(v, list) else letters(v)),
            (POSS.replace("(?:", "(", 1) + r" (?:number of )?(?:letters|length|letter count)", None),
            (r"(?:the )?(?:number|count) of (?:times )?(?:the letter )?['\"]?([a-z])['\"]?(?:'s|s)? (?:that )?(?:appears? )?in " + X + r"|how many times (?:does )?(?:the letter )?['\"]?([a-z])['\"]? (?:appears? )?in " + X, "char"),
            (r"what do (?:the |its |all )?digits (?:of|in) " + X + r" add up to", lambda v: sum(int(ch) for ch in show(as_num(v)) if ch.isdigit())),
            (r"what do (?:the |all )?(?:numbers|values|elements|entries) (?:of|in) " + X + r" add up to", lambda v: sum(v) if isinstance(v, list) else None),
            (r"(?:the )?(?:number|count) of vowels (?:in|of) " + X + "|(?:the )?vowels in " + X, lambda v: sum(ch in "aeiou" for ch in str(v).lower())),
            (r"(?:the )?(?:sum|total) of (?:the |all )?digits (?:in|of) " + X + "|(?:the )?digit sum of " + X, lambda v: sum(int(ch) for ch in show(as_num(v)) if ch.isdigit())),
            (r"(?:the )?(?:sum|total) of " + X, lambda v: sum(v) if isinstance(v, list) else None),
            (r"(?:the )?(?:number|count) of (?:numbers|elements|items|entries|values|terms) (?:in|of) " + X + r"|how many (?:numbers|elements|items|entries|values|terms) (?:are )?(?:there )?in " + X, lambda v: len(v) if isinstance(v, list) else None),
            (r"(?:the )?(?:english )?word for " + X, lambda v: words(as_num(v)) if is_num(v) else None),
            (r"(?:the )?(?:largest|biggest|maximum|highest|max|best|top|greatest) (?:number |value |one |entry |element |item )?(?:in|of) " + X, lambda v: max(v) if isinstance(v, list) else None),
            (r"(?:the )?(?:smallest|minimum|lowest|min|worst|least) (?:number |value |one |entry |element |item )?(?:in|of) " + X, lambda v: min(v) if isinstance(v, list) else None),
            (r"(?:the )?(?:first|initial|opening) (?:number|element|item|value|entry|one|term) (?:in|of) " + X, lambda v: v[0] if isinstance(v, list) and v else None),
            (r"(?:the )?(?:last|final|ending) (?:number|element|item|value|entry|one|term) (?:in|of) " + X, lambda v: v[-1] if isinstance(v, list) and v else None),
            (X + r",? (?:spelled|spelt|written|read) (?:backwards?|in reverse)|" + X + r" reversed", lambda v: str(v)[::-1].lower() if not isinstance(v, list) else v[::-1]),
            (X + r" in (?:all )?(?:capitals|capital letters|upper ?case|caps)", lambda v: str(v).upper()),
            (X + r",? (?:as a word|in words|written out(?: in words)?|spelled out)", lambda v: words(as_num(v)) if is_num(v) else None),
            (r"(?:the )?(?:weekday|day of the week) (?:of|for|on) " + X, lambda v: v.strftime("%A") if isinstance(v, date) else None),
        ]
        for i, (pat, f) in enumerate(tries):
            m = re.fullmatch(pat, low)
            if not m:
                continue
            if f == "char":
                g = [x for x in m.groups() if x is not None]
                return str(self.word_np(s[low.rindex(g[1]):])).lower().count(g[0].rstrip("s'") if len(g[0]) > 1 else g[0])
            if f is None:            # "its letters"
                ref = {"its": None, "their": None, "his": None, "her": None}.get(m.group(1), None)
                return letters(self.last(str) if m.group(1) not in ("its", "their") else self.last())
            g = next(x for x in m.groups() if x is not None)
            if re.search(r" (?:plus|minus|times|added to|multiplied by|divided by|less) ", g):
                continue          # "the digits of X plus Y": the operator binds looser than "of"
            start = low.index(g)
            try:
                v = f(self.word_np(s[start:start + len(g)]) if i < 6 else self.np(s[start:start + len(g)]))
            except Fail:
                continue
            if v is None:
                continue
            return clean(v)
        # "the first two numbers of X" multiplied etc. handled as a list slice
        m = re.fullmatch(r"(?:the )?first (two|three|\d) (?:numbers|elements|items|values) (?:in|of) (.+)", low)
        if m:
            v = self.np(s[m.start(2):])
            n = NUMWORD.get(m.group(1)) or int(m.group(1))
            if not isinstance(v, list):
                raise Fail("not a list")
            return v[:n]
        # possessive superlative on a tool list: "her best round", "Delphine's best round"
        m = re.fullmatch(r"(?:(?:his|her|their|its)|\w+'s) (best|highest|top|largest|biggest|worst|lowest|smallest) (\w+?)s?", low)
        if m:
            lst = self.tool_list(m.group(2))
            if lst is not None:
                return max(lst) if m.group(1) in ("best", "highest", "top", "largest", "biggest") else min(lst)
        return None

    def tool_list(self, noun):
        for k, v in self.tool.items():
            if isinstance(v, list) and k.lower().rstrip("s").startswith(noun.rstrip("s")):
                return v
        return None

    def holder(self, what):
        for p in self.people():
            got = self.ask(f"What is {p} carrying?")
            if got and str(what).lower() in got.split(","):
                return p
        raise Fail("nobody holds it")

    def np_or_text(self, t):
        t = t.strip()
        low = t.lower()
        if re.fullmatch(r"(?:the )?\w+", low) and not re.fullmatch(REF, low):
            # a plain story noun ("the oar", "Mary"), unless it names a tool field
            k = low.removeprefix("the ")
            for key, v in self.tool.items():
                if key.lower() == k and isinstance(v, str):
                    return v
            return t
        if re.fullmatch(r"i|me", low) and "name" in self.facts:
            return self.facts["name"]
        try:
            return self.np(t)
        except Fail:
            return t

    def people(self):
        return sorted({w for line in self.c.story for w in re.findall(r"\b([A-Z][a-z]+)\b", line)} - {"The", "Then", "After", "Afterwards", "Later", "Next", "Finally"})

    def ask(self, q):
        if any(" UNKNOWN " in line for line in self.c.story):
            raise Fail("a story event I cannot read")
        from events import reason
        return reason(" ".join(self.c.story + [q]))[0]

    def where(self, what):
        if not self.c.story:
            raise Fail("no story")
        w = str(what)
        if w.lower() in ("i", "me") and "name" in self.facts:
            w = self.facts["name"]
        q = f"Where is {w}?" if w[:1].isupper() and not w.lower().startswith("the ") else f"Where is the {w.lower().removeprefix('the ')}?"
        a = self.ask(q)
        if not a or a == "Unknown":
            raise Fail("story does not say")
        return a

    def listrule(self, s, low):
        m = (re.fullmatch(r"(?:what )?(\[.*\]) (?:becomes|would become|turns into)", low)
             or re.fullmatch(r"(?:the )?(?:result|output) (?:of|for|from) (?:applying )?(?:the |that |this )?rule (?:to|on) (.+)", low)
             or re.fullmatch(r"(?:the )?(?:result|output) for (\[.*\])", low))
        if m:
            return self.apply_rule(self.np(s[m.start(1):m.end(1)]))
        return None

    def apply_rule(self, lst):
        if not isinstance(lst, list):
            raise Fail("rule needs a list")
        v = self.c.list_rule("[" + ", ".join(str(int(x)) for x in lst) + "]")
        if v is None:
            raise Fail("no rule fits")
        return v

    def toolref(self, s, low):
        if not self.tool:
            return None
        keys = {k.lower().replace("_", " "): v for k, v in self.tool.items()}
        m = (re.fullmatch(r"(?:the |my |its |his |her |their )?(.+?)(?: (?:from|in|of|on) (?:the |my |that )?(?:\w+ ?){1,2})?", low))
        cands = []
        for k, v in keys.items():
            for pat in (rf"(?:the |my |its |his |her |their |this )?{re.escape(k)}(?: (?:from|in|of|on|for) (?:the |my |that |this )?[\w ]+)?",
                        rf"[\w]+'s {re.escape(k)}", rf"(?:the )?{re.escape(k)} of [\w ]+"):
                if re.fullmatch(pat, low):
                    cands.append((len(k), v))
        if cands:
            v = max(cands)[1]
            if isinstance(v, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
                return date(*map(int, v.split("-")))
            return v
        words_ = set(re.findall(r"[a-z]+", low))
        if words_ & {"plus", "minus", "times", "divided", "and", "over", "multiplied"} or re.search(r"\d", low):
            return None
        fuzzy = [(len(k), v) for k, v in keys.items() if set(k.split()) <= words_ and len(words_ - set(k.split()) - FILLER) <= 3]
        if fuzzy:
            v = max(fuzzy)[1]
            return date(*map(int, v.split("-"))) if isinstance(v, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", v) else v
        d = self.derived(low, keys)
        if d is not None:
            return d
        # match the phrase's words to field names by stem or by the models' word neighbours (two hops)
        flat = {}
        def walk(t, pre):
            for k, v in t.items():
                walk(v, pre + k + " ") if isinstance(v, dict) else flat.setdefault((pre + k).lower().replace("_", " "), v)
        walk(self.tool, "")
        ns = neighbors()
        S1 = lambda x: {x[:4]} | {y[:4] for y in ns.get(x, [])}
        S2 = lambda x: S1(x).union(*[S1(y) for y in ns.get(x, [])[:6]])
        ws = [w for w in re.findall(r"[a-z]+", low) if w not in TOOLFRAME]
        isdate = lambda v: isinstance(v, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", v)
        score = {}
        for k in flat:
            for w in ws:
                r = max((3 if w[:4] == t[:4] else 2 if t[:4] in S1(w) or w[:4] in S1(t) else 1 if t[:4] in S2(w) or w[:4] in S2(t) else 0) for t in k.split())
                score[k] = score.get(k, 0) + r
        top = sorted(score.items(), key=lambda x: -x[1])
        hit = [w for w in ws if any(w[:4] == t[:4] or t[:4] in S2(w) or w[:4] in S2(t) for k in flat for t in k.split())]
        if top and top[0][1] >= 1 and (len(top) == 1 or top[1][1] < top[0][1]) and len(ws) - len(hit) <= min(1, len(hit)):
            v = flat[top[0][0]]
        elif re.search(r"\b(?:date|day|when|then|event)\b", low) and len([k for k in flat if isdate(flat[k])]) == 1 and len([w for w in ws if w not in hit and not re.match(r"date|day|when|then|event|calendar|leave|depart|join|start|happen", w)]) <= 1:
            v = next(flat[k] for k in flat if isdate(flat[k]))
        elif re.search(r"\bhow much\b|\bcost\b", low) and any("price" in k for k in flat):
            v = next(flat[k] for k in flat if "price" in k)
        else:
            return None
        return date(*map(int, v.split("-"))) if isdate(v) else v

    def derived(self, low, keys):
        num = {k: as_num(v) for k, v in keys.items() if is_num(v)}
        qty = next((num[k] for k in ("quantity", "items", "count", "qty", "units", "hours") if k in num), None)
        price = next((num[k] for k in ("unit price", "price", "rate", "price each", "cost each") if k in num), None)
        if re.search(r"\b(?:total|cost|price|bill|charge|owe|pay)\b", low) and qty is not None and price is not None and not re.search(r"\bunit\b", low):
            return clean(qty * price + sum(num.get(k, 0) for k in ("fee", "shipping", "tax")) - num.get("discount", 0))
        dates = {k: date(*map(int, v.split("-"))) for k, v in keys.items() if isinstance(v, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", v)}
        if re.search(r"\b(?:nights?|days?|long|length|stay|duration)\b", low) and len(dates) == 2:
            a, b = sorted(dates.values())
            return (b - a).days
        return None

    # ------------------------------------------------ truth-teller puzzles (asks.py)
    def logicref(self, s, low):
        if not hasattr(self, "_puzzle"):
            self._puzzle = asks.puzzle(self.text, self.facts.get("name", "Me"), self.tool)
        return asks.pq(low, self._puzzle, self.facts.get("name", "Me"))

    def binary(self, s, low):
        m = re.match(r"(?:the )?(sum|total|product|difference|quotient) (?:of|between) ", low)
        if m:
            for a in re.finditer(r" and ", low[m.end():]):
                try:
                    x, y = as_num(self.np(s[m.end():m.end() + a.start()])), as_num(self.np(s[m.end() + a.end():]))
                except Fail:
                    continue
                if x is not None and y is not None:
                    return clean({"sum": x + y, "total": x + y, "product": x * y, "difference": abs(x - y), "quotient": x / y if y else None}[m.group(1)])
        for pat, f in ((r" (?:minus|less) ", lambda a, b: a - b), (r" (?:plus|added to|and) ", lambda a, b: a + b),
                       (r" (?:times|multiplied by) ", lambda a, b: a * b), (r" (?:divided by|over) ", lambda a, b: a / b)):
            ms = list(re.finditer(pat, low))
            for m in reversed(ms):
                try:
                    a, b = self.np(s[:m.start()]), self.np(s[m.end():])
                except Fail:
                    continue
                if is_num(a) and is_num(b):
                    return clean(f(as_num(a), as_num(b)))
        return None

    # ---------------------------------------------------------------- options for synonym questions
    def options(self, t):
        t = t.strip().strip("?.!:").strip()
        parts = [p.strip().strip("'\"") for p in re.split(r",\s*(?:or\s+|and\s+)?|\s+or\s+|\s+and\s+", t) if p.strip()]
        if len(parts) >= 2 and all(re.fullmatch(r"[a-zA-Z-]+", p) for p in parts):
            return parts
        if re.fullmatch(r"(?:the )?options?(?: (?:in|from) (?:that|the) result)?|(?:these|those|them)", t.lower()):
            for v in self.tool.values():
                if isinstance(v, list) and all(isinstance(x, str) for x in v):
                    return v
        raise Fail("no options")

    def pick_synonym(self, target, opts):
        target = str(target).lower()
        ns = neighbors()
        best, score = None, -1
        for o in opts:
            ol = o.lower()
            s = 0
            if ol in ns.get(target, []):
                s = max(s, 100 - ns[target].index(ol))
            if target in ns.get(ol, []):
                s = max(s, 100 - ns[ol].index(target))
            s += 3 * len(set(ns.get(target, [])) & set(ns.get(ol, [])))
            pair = [sorted((target, ol))]
            s = 999 if pair[0] in LEX["syn"] else -1 if pair[0] in LEX["ant"] else s
            if s > score:
                best, score = o, s
        if score <= 0:
            raise Fail("no synonym evidence")
        return best

    # ---------------------------------------------------------------- reduce skill phrases to literals
    # A recogniser finds a skill phrase anywhere in a clause, evaluates it and puts a literal in its
    # place, so every skill phrasing composes with every operation. Slots take the longest piece of
    # text that evaluates to the right kind of value.
    def slot(self, s, i, ok, sep=None):
        ends = sorted({m.start() for m in re.finditer(r"(?=[\s,?.!;:]|$)", s[i:])}, reverse=True)
        used = set(self.used)
        for j in ends:
            self.used = set(used)
            if sep and not re.match(sep, s[i + j:]):
                continue
            piece = s[i:i + j].strip(" ,'\"")
            if not piece:
                continue
            try:
                v = self.np(piece)
            except (Fail, TypeError, ValueError, AttributeError, IndexError, KeyError, ZeroDivisionError):
                continue
            if ok(v):
                return v, i + j + (re.match(sep, s[i + j:]).end() if sep else 0)
        self.used = used
        return None

    def lit(self, v):
        if isinstance(v, (list, date)) or is_num(v):
            return show(v) if not isinstance(v, date) else v.isoformat()
        return "'" + str(v) + "'"

    def reduce(self, s):
        for _ in range(6):
            t = self.reduce1(s)
            if t == s:
                break
            s = t
        return s

    def reduce1(self, s):
        D = lambda v: isinstance(v, (date, tuple))
        L = r"(\[[-\d,\s]*\])"
        for pat in (r"(?:the )?(?:list|output|result|answer)s? (?:that )?(?:you|we) (?:get|end up with|obtain) (?:from|for|out of|by applying the rule to) " + L,
                    r"(?:what )?" + L + r" (?:becomes|turns into|would become|will become|gives|maps to|is turned into|is mapped to|yields|produces|is sent to|changes into)(?!\s*\[)",
                    r"(?:the )?(?:output|result)s? (?:for|of|from) (?:applying (?:the |that |this )?rule to )?" + L,
                    r"(?:(?:use|apply|run|using|applying) )?(?:the |that |this )?(?:same )?(?:rule|pattern) (?:applied to|on|to) " + L):
            m = re.search(pat, s, re.I)
            if m:
                try:
                    return s[:m.start()] + self.lit(self.apply_rule(self.np(m.group(1)))) + s[m.end():]
                except Fail:
                    pass
        m = re.search(r"\b(?:numbers?|entry|entries|elements?|values?|items?|ones?|terms?) (?:that )?(?:you|we) (?:get|end up with) (?:from|for|out of) " + L, s, re.I)
        if m:
            try:
                return s[:m.start()] + m.group(0).split()[0] + " in " + self.lit(self.apply_rule(self.np(m.group(1)))) + s[m.end():]
            except Fail:
                pass
        m = re.search(r"\b(?:how many days (?:are there |is it |will it be )?|(?:the )?(?:number|count) of days |count the days |days )(?:from|between|since|starting) ", s, re.I)
        if m:
            a = self.slot(s, m.end(), D, r"\s*,?\s+(?:to|and|until|till|through)\s+")
            b = a and self.slot(s, a[1], D)
            if b:
                x, y = a[0], b[0]
                x = date(y.year, *x) if isinstance(x, tuple) and isinstance(y, date) else x
                y = date(x.year, *y) if isinstance(y, tuple) and isinstance(x, date) else y
                if isinstance(x, date) and isinstance(y, date):
                    return s[:m.start()] + str(abs((y - x).days)) + s[b[1]:]
        s = re.sub(r"\b(it|that|my birthday|that day|the date) (falls?|lands?|is|comes?) on in (\d{4})", r"\1 in \3 \2 on", s, flags=re.I)
        m = re.search(r"\b(?:(?:what|which) (?:day of the week|weekday|day) (?:is|was|will be|does|did|do|would) |(?:(?:what|which) )?(?:the )?(?:name of the )?(?:day of the week|weekday|day) (?:of |for |that |on which |when )?)", s, re.I)
        if m:
            a = self.slot(s, m.end(), lambda v: isinstance(v, date), r"\s+(?:falls?|lands?|is|was|will be|occurs?|happens?|comes?)\b(?: on)?|\s*[?.,]|$")
            if a:
                return s[:m.start()] + self.lit(a[0].strftime("%A")) + s[a[1]:]
        st = [(r"(?:the )?(?:number|count) of (?:things|objects|items) (\w+) (?:is|was) (?:carrying|holding)|how many (?:things|objects|items) (?:is|does) (\w+) (?:carrying|holding|carry|hold|have)", lambda w: as_num(self.ask(f"How many objects is {w.capitalize()} carrying?").replace("none", "0"))),
              (r"(?:the name of )?(?:the (?:person|one) (?:who(?:'s| is)? )?(?:has|holds|holding|carrying|carries|with|got)|whoever (?:has|holds|is holding|is carrying|got|carries)|who (?:has|holds|is holding|is carrying)) (?:the )?(\w+)(?: now)?", self.holder),
              (r"(?:wherever|the (?:room|place|location|spot) (?:where |that )?|where )(?:the )?(\w+) (?:is|ended up|ends up|was left)(?: in| at)?(?: now| right now| at the end)?|(?:which|what) (?:room|place|location) is (?:the )?(\w+) in(?: now)?|(\w+)'s (?:current )?(?:location|room|whereabouts)|(?:the )?(?:place|room|location) (?:with|containing|holding|that has) (?:the )?(\w+)", lambda w: self.where(self.np_or_text(w)))]
        for pat, f in st:
            m = re.search(pat, s, re.I)
            if m and self.c.story:
                try:
                    return s[:m.start()] + self.lit(f(next(g for g in m.groups() if g))) + s[m.end():]
                except Fail:
                    pass
        return self.synspan(s)

    OPT = r"(?:\(?[a-e]\)\s*)?['\"]?[a-z-]+['\"]?"
    OPTS = OPT + r"(?:(?:\s*,\s*(?:or\s+|and\s+)?|\s+or\s+|\s*/\s*|\s+(?=\(?[a-e]\)))" + OPT + r"){1,6}"
    MARK = (r"(?:(?:is|are) )?(?:a |the )?(?:synonym|another word|other word) (?:of|for)|(?:that |which )?(?:means?|meaning)(?: the same(?: thing)? as)?"
            r"|(?:(?:is|are) )?(?:the )?(?:same|similar)(?: in meaning)? (?:as|to)|(?:(?:is|are) )?(?:closest|nearest) (?:in meaning )?to")

    def synspan(self, s):
        if re.search(r"\bmeans? the same(?: thing)?\s*[.?!]?\s*$", s, re.I):      # no target: the word in hand
            s = re.sub(r"\b(means?) the same(?: thing)?(\s*[.?!]?\s*)$", lambda m: m.group(1) + " " + self.lit(self.last(str)) + m.group(2), s, flags=re.I)
        mk = re.search(r"\b(?:" + self.MARK + r")\s+", s, re.I)
        if not mk:
            return s
        m = re.match(r"['\"‘]([A-Za-z-]+)['\"’]|(?!(?:it|that|this|them|my|the|its|his|her|their)\b)([A-Za-z-]+)(?=\s*[:,?.)]|\s+(?:from|among|in|out of)\b|\s*$)", s[mk.end():])
        tg = (m.group(1) or m.group(2), mk.end() + m.end()) if m else self.slot(s, mk.end(), lambda v: isinstance(v, str) and re.fullmatch(r"[A-Za-z-]+", v), r"\s*[:,?.]|\s+(?:from|among|in|out of)\b|$")
        if not tg:
            return s
        best = None
        for o in re.finditer(self.OPTS, s, re.I):
            opts = [x.strip("'\"") for x in re.findall(r"(?:\([a-e]\)\s*)?(['\"]?[a-z-]+['\"]?)", o.group(0).replace(" or ", " , ").replace(" and ", " , "), re.I) if x.lower() not in ("or", "and")]
            if len([x for x in opts if x.lower() != str(tg[0]).lower()]) >= 2 and (o.start() >= tg[1] or o.end() <= mk.start()):
                best = (o, opts)
        if not best:
            return s
        o, opts = best
        a, b = min(o.start(), mk.start()), max(o.end(), tg[1])
        mid = s[min(o.end(), mk.start()):max(o.start(), tg[1])] if o.start() > mk.start() else s[o.end():mk.start()]
        if o.start() > mk.start() and not re.fullmatch(r"[\s'\"’]*(?::|,? ?(?:from|among|in|out of)(?: (?:this|the|these|those) (?:list|options|choices|words))?:?)\s*", s[tg[1]:o.start()], re.I):
            return s
        if o.start() < mk.start() and not re.fullmatch(r"[\s,]*(?:that|which|is|are)?\s*", s[o.end():mk.start()], re.I):
            return s
        h = re.search(r"\b(?:(?:which|whichever)(?: (?:one|word|option)s?)?(?: (?:of|among|from|out of|in)(?: (?:these|those|them|the following|the (?:words?|options?|list|choices)))?)?|"
                      r"(?:the|a|one) (?:word|one|option|synonym)s?(?: (?:of|among|from|out of|in)(?: (?:these|the following|this list|the list|the options))?)?)[:,]?\s*(?:(?:is|are) )?$", s[:a], re.I)
        if h:
            a = h.start()
        try:
            return s[:a] + self.lit(self.pick_synonym(tg[0], [x for x in opts if x.lower() != str(tg[0]).lower()])) + s[b:]
        except Fail:
            return s

    # ---------------------------------------------------------------- clauses
    POSTFIX = [
        (r",?\s*(?:times|multiplied by)\s+(.+)$", lambda v, a: v * a),
        (r",?\s*(?:plus|added to)\s+(.+)$", lambda v, a: v + a),
        (r",?\s*(?:minus|less)\s+(.+)$", lambda v, a: v - a),
        (r",?\s*divided by\s+(.+)$", lambda v, a: v / a),
        (r",?\s*squared$", lambda v, a: v * v),
        (r",?\s*cubed$", lambda v, a: v ** 3),
        (r",?\s*doubled$", lambda v, a: v * 2),
        (r",?\s*halved$", lambda v, a: v / 2),
    ]
    WORDFIX = [
        (r",?\s*(?:spelled|spelt|written|read) (?:backwards?|in reverse)$|,?\s*reversed$", lambda v: str(v)[::-1].lower()),
        (r",?\s*in (?:capitals|capital letters|upper ?case|caps)$", lambda v: str(v).upper()),
        (r",?\s*(?:as a word|in words|written out)$", lambda v: words(as_num(v)) if is_num(v) else None),
    ]

    def clause(self, raw):
        """Return (value, is_output, verdict_text), applying any trailing operation to the rest."""
        raw = self.reduce(raw)
        s = raw.strip().rstrip("?.!").strip()
        m = re.search(r",?\s*(?:if|given that|assuming) i(?:'m| am) (\d+)(?: years old)?", s, re.I)
        if m:
            self.facts["age"] = f"{m.group(1)} years old"
            s = s[:m.start()] + s[m.end():]
            raw = s
        s = re.sub(r"^(?:(?:and|then|also)\s+)?(?:tell me|give me|say|let me know)\s+(?=how|what|which|the)", "", s, flags=re.I)
        for pat, f in self.POSTFIX:
            m = re.search(pat, s, re.I)
            if m and m.start() > 0 and re.match(r"(?:how many|what|which|count|the|where)\b", s, re.I) and s[:m.start()].count("(") == s[:m.start()].count(")"):
                head = s[:m.start()]
                if re.search(r"\b(?:multiply|divide|add|subtract)\b", head, re.I):
                    continue
                try:
                    v, out, verdict = self.clause1(head)
                except Fail:
                    continue
                a = as_num(self.np(m.group(1))) if m.groups() else None
                if not is_num(v) or (m.groups() and a is None):
                    continue
                return clean(f(as_num(v), a)), True, None
        for pat, f in self.WORDFIX:
            m = re.search(pat, s, re.I)
            if m and m.start() > 0 and re.match(r"(?:how many|what|which|who|count|the|where)\b", s, re.I):
                try:
                    v, out, verdict = self.clause1(s[:m.start()])
                except Fail:
                    continue
                r = f(v)
                if r is not None:
                    return r, True, None
        return self.clause1(raw)

    def clause1(self, raw):
        s = raw.strip().strip(",;").strip()
        s = re.sub(r"^if you\s+", "", s, flags=re.I)
        s = re.sub(r"\b(it|that|what|who|where|there|here)'s\b", r"\1 is", s, flags=re.I)
        s = re.sub(r"\s*\(a, e, i, o,? (?:and )?u\)", "", s)
        s = re.sub(r",?\s*\(?(?:ignor\w*|not counting|excluding|without counting) (?:any |the )?(?:spaces?|hyphens?|punctuation)(?:,? (?:and|or) (?:any |the )?(?:spaces?|hyphens?|punctuation))*\)?", "", s, flags=re.I)
        s = re.sub(r"^(?:what do you get|what would you get|what is the result) (?:if|when) you\s+|^how (?:do|would|can) (?:you|i|we) (?=spell|write|say)", "", s, flags=re.I)
        s = re.sub(r"^(?:using|with) (?:the same|that|this|the) rule on (.+?),\s*", r"apply the rule to \1, ", s, flags=re.I)
        s = re.sub(r"^(?:(?:finally|after that|lastly|plus)\b[,\s]*)+", "", re.sub(asks.FRAME, "", s, flags=re.I), flags=re.I)
        if not s.strip(" ,.?!"):
            return None, False, "__skip__"
        s = re.sub(r"^(?:(?:can|could|would) you(?: please)?|please|i'?d like (?:you )?to|i want (?:you )?to|let me know|i need)\s+", "", s, flags=re.I)
        s = re.sub(r"[,\s]+(?:for me|please|together|right now|now)\s*([?.!]*)$", r"\1", s, flags=re.I)
        q = s.rstrip("?.!").strip()
        low = q.lower()
        tell = re.match(r"(?:tell me|give me|say|show me|let me know|report|state)\s+", low)
        if tell:
            q, low = q[tell.end():], low[tell.end():]
        sl = lambda m, i: q[m.start(i):m.end(i)]

        # yes/no checks and parity
        m = (re.fullmatch(r"(?:whether|if|is) (.+?) (?:is )?(?:an? )?(even or odd|odd or even|even|odd)(?: or (?:even|odd))?(?: number)?", low)
             or re.fullmatch(r"(?:is|whether|if) (.+?) (even|odd)(?: or (?:even|odd))?", low))
        if m:
            x = self.ref_or_np(sl(m, 1))
            n = as_num(x)
            if n is None or n != int(n):
                raise Fail("parity of non-integer")
            return n, False, f"{show(n)} is {'even' if n % 2 == 0 else 'odd'}"
        m = re.fullmatch(r"(?:even or odd|odd or even)", low)
        if m:
            n = self.last("num")
            return n, False, f"{show(n)} is {'even' if n % 2 == 0 else 'odd'}"
        m = re.fullmatch(r"(?:whether|if|is|does|do) (.+?) (?:is |are )?(?:an? )?(?:multiple of|divisible by|divide evenly by) (.+)", low)
        if m:
            n, k = as_num(self.ref_or_np(sl(m, 1))), as_num(self.np(sl(m, 2)))
            if n is None or not k:
                raise Fail("bad multiple check")
            yes = n % k == 0
            return n, False, f"{show(n)} {'is' if yes else 'is not'} a multiple of {show(k)}, so {'yes' if yes else 'no'}"
        m = re.fullmatch(r"(?:whether|if|is) (.+?) (?:is )?(greater|more|bigger|larger|less|smaller|fewer) than (.+)", low)
        if m:
            a, b = as_num(self.ref_or_np(sl(m, 1))), as_num(self.np(sl(m, 3)))
            yes = a > b if m.group(2) in ("greater", "more", "bigger", "larger") else a < b
            return a, False, f"{show(a)}, so {'yes' if yes else 'no'}"
        m = re.fullmatch(r"(?:does|is) (.+?) (?:mean the same(?: thing)? as|(?:a )?synonym (?:of|for)|similar to|another word for) (.+)", low)
        if m:
            a, b = str(self.ref_or_word(sl(m, 1))), str(self.word_np(sl(m, 2)))
            try:
                yes = self.pick_synonym(a, [b, "zzzz"]) == b
            except Fail:
                yes = False
            return "yes" if yes else "no", True, None
        # logic puzzle questions
        pq = self.logicref(q, low)
        if pq is not None:
            return pq, True, None
        # synonym choice
        m = re.fullmatch(r"which (?:one )?of (.+?) (?:is|means) (?:a synonym (?:of|for)|the same as|similar to) (.+)", low)
        if m:
            o, t = sl(m, 1), sl(m, 2)
            if ":" in t:
                t, o = t.split(":", 1)
            return self.pick_synonym(self.np(t), self.options(o)), True, None
        # counting questions become noun phrases
        C = r"['\"]?([a-z])['\"]?"
        for p, r in ((r"how many letters (?:are )?(?:there )?(?:in|does|do|is) (.+?)(?: (?:have|has|contain|contains|take))?|how long is (.+)|(?:count )?(?:the )?(?:number of )?letters (?:in|of) (.+)|count (?:the letters|how many letters) (?:in )?(.+?)(?: (?:has|have))?", "the number of letters in "),
                     (r"how many vowels (?:are )?(?:there )?(?:in|does|do|is) (.+?)(?: (?:have|has|contain|contains))?|count (?:the )?vowels (?:in )?(.+)", "the number of vowels in "),
                     (r"how many (?:times does )?(?:the letter )?" + C + r"(?:'s|s)? (?:are |appear |appears |occur |show up )?(?:are )?(?:there )?in (.+)|how many " + C + r"(?:'s|s) (?:does|do) (.+?) (?:have|has|contain)|count (?:the )?(?:letter )?" + C + r"(?:'s|s)? in (.+)|count (?:how many )?(?:times )?(?:the letter )?" + C + r" (?:appears )?in (.+)", "")):
            m = re.fullmatch(p, low)
            if m:
                g = [x for x in m.groups() if x]
                return self.np(r + g[0] if r else f"the number of {g[0]} in {g[1]}"), True, None
        m = re.fullmatch(r"(?:count )?(?:its|their|his|her) letters|how many letters (?:it|that|that word|that name|that place|that weekday|the word|the name) (?:has|have|contains)", low)
        if m:
            return letters(self.last(str)), True, None
        # story questions
        m = re.fullmatch(r"where (?:is|are|was|did) (.+?)(?: (?:now|end up|go|at the end|right now))?", low)
        if m:
            return self.where(self.np_or_text(sl(m, 1))), True, None
        m = re.fullmatch(r"where am i(?: now)?", low)
        if m:
            return self.where("I"), True, None
        m = re.fullmatch(r"who (?:has|holds|is holding|is carrying|ended up with|ends up with|got) (.+?)(?: now)?", low)
        if m:
            return self.np("the person who has " + sl(m, 1)), True, None
        m = re.fullmatch(r"what (?:is|does) (\w+) (?:carrying|holding|have|carry|hold)", low)
        if m:
            return self.ask(f"What is {m.group(1).capitalize()} carrying?"), True, None
        m = re.fullmatch(r"how many (?:people|persons) (?:are )?(?:in|at) (?:the )?(\w+)", low)
        if m:
            return sum(self.ask(f"Where is {p}?") == m.group(1) for p in self.people()), True, None
        # dates
        m = re.fullmatch(r"(?:what|which) (?:day of the week|weekday|day) (?:is|was|will be|does|did|falls?) (.+?)(?: (?:on|fall on|falls on|land on|be))?(?: in (\d{4}))?", low)
        if m:
            x = sl(m, 1) + (f" in {m.group(2)}" if m.group(2) else "")
            d = self.np(x)
            if not isinstance(d, date):
                raise Fail("not a date")
            return d.strftime("%A"), True, None
        m = re.fullmatch(r"how many days (?:after|before) (.+?) (?:is|was|will be|comes?) (.+)", low)
        if m:
            a, b = self.np(sl(m, 1)), self.np(sl(m, 2))
            if not (isinstance(a, date) and isinstance(b, date)):
                raise Fail("not dates")
            return abs((b - a).days), True, None
        m = (re.fullmatch(r"(?:how many days (?:are there |is it |will it be )?|count the days |the number of days )(?:from|between|since) (.+?) (?:to|and|until|till) (.+)", low))
        if m:
            a, b = self.np(sl(m, 1)), self.np(sl(m, 2))
            if not (isinstance(a, date) and isinstance(b, date)):
                raise Fail("not dates")
            return abs((b - a).days), True, None
        # age questions
        m = re.fullmatch(r"(?:in )?how many (?:more )?years (?:until|till|before|will (?:it take for )?i|do i have (?:left )?(?:until|before)) (?:i )?(?:turn|be|reach|hit) (\d+)", low)
        if m:
            return int(m.group(1)) - as_num(self.np("my age")), True, None
        m = re.fullmatch(r"how old will i be in (\d+) years|my age in (\d+) years", low)
        if m:
            return as_num(self.np("my age")) + int(m.group(1) or m.group(2)), True, None
        m = re.fullmatch(r"(?:add up|sum|total(?: up)?) (?:the |all )?digits (?:of|in) (.+)", low)
        if m:
            x = self.ref_or_np(next(g for g in m.groups() if g))
            if not is_num(x):
                raise Fail("digits of non-number")
            return sum(int(ch) for ch in show(as_num(x)) if ch.isdigit()), False, None
        m = re.fullmatch(r"take (.+?) (?:away )?from (.+)", low)
        if m:
            a, b = as_num(self.np(sl(m, 1))), as_num(self.np(sl(m, 2)))
            if a is None or b is None:
                raise Fail("non-number")
            return clean(b - a), True, None
        m = re.fullmatch(r"(?:from|out of|among|the options are|choose from|pick from) (.+)", low)
        if m:
            self.pending = self.options(sl(m, 1))
            return None, False, "__skip__"
        m = re.fullmatch(r"(?:pick|choose|select|find|give me|which is) (?:the |a )?(?:synonym (?:of|for)|word (?:that means|meaning)|one that means) (.+)", low)
        if m and getattr(self, "pending", None):
            return self.pick_synonym(self.np(sl(m, 1)), self.pending), True, None
        m = re.fullmatch(r"(?:what (?:do|does) )?(?:its|their|the) digits add up to", low)
        if m:
            return sum(int(ch) for ch in show(self.last("num")) if ch.isdigit()), True, None
        m = re.fullmatch(r"add (?:up )?(?:the |all )?(?:results?|numbers|values|elements|items|them|those|it up|the (?:resulting )?list)(?: up)?|add (?:it|them|those) (?:all )?up|sum (?:it|them|those|the result|the list)(?: up)?|total (?:it|them) up", low)
        if m:
            lst = self.last(list)
            return sum(lst), False, None
        # list rules
        m = (re.fullmatch(r"(?:what (?:would|does|will) )?(\[.*?\]) (?:become|turn into|give|map to)", low)
             or re.fullmatch(r"(?:what do you get for|what about|apply (?:the |that |this |the same )?rule to|apply (?:it|that|this|the same) to|use (?:the |that |this )?rule on|run (?:the |that |this )?rule on) (.+?)", low))
        if m:
            x = self.np(sl(m, 1))
            if not isinstance(x, list):
                raise Fail("rule target is not a list")
            return self.apply_rule(x), True, None
        m = re.fullmatch(r"(?:take|start with|begin with|use) (.+?)(?:,? (?:and )?apply (?:the |that |this )?rule(?: to it)?)?", low)
        if m and not re.search(r"\b(?:digit sum|away|from)\b", low):
            x = self.np(sl(m, 1))
            if re.search(r"apply", low):
                return self.apply_rule(x), True, None
            return x, False, None
        m = re.fullmatch(r"apply (?:the |that |this )?rule", low)
        if m:
            return self.apply_rule(self.last(list)), False, None
        # arithmetic instructions on the running value or on named values
        for p, f in RUN:
            m = re.fullmatch(p, re.sub(RUNW, lambda m: {"mu": "* ", "ti": "* ", "di": "/ ", "ad": "+ ", "pl": "+ "}.get(m.group(0)[:2], "- "), low.strip(" =?")))
            try:
                v = m and f(self.last(), *[g if len(g) == 1 and g.isalpha() else as_num(self.np(g)) for g in m.groups()])
            except (Fail, TypeError):
                continue
            if v is not None:
                return clean(v), False, None
        V = r"(.+?)"
        arith = [
            (r"(?:multiply|times) " + V + r" (?:by|and|with) " + V, lambda a, b: a * b),
            (r"divide " + V + r" by " + V, lambda a, b: a / b),
            (r"add " + V + r" to " + V, lambda a, b: b + a),
            (r"add " + V + r" and " + V, lambda a, b: a + b),
            (r"subtract " + V + r" from " + V, lambda a, b: b - a),
        ]
        for pat, f in arith:
            m = re.fullmatch(pat, low)
            if not m:
                continue
            a, b = as_num(self.np(sl(m, 1))), as_num(self.np(sl(m, 2)))
            if a is None or b is None:
                raise Fail("arithmetic on non-number")
            return clean(f(a, b)), False, None
        m = re.fullmatch(r"(double|triple|halve|square|cube)(?: (.+))?", low)
        if m:
            x = as_num(self.ref_or_np(sl(m, 2))) if m.group(2) else self.last("num")
            if x is None:
                raise Fail("not a number")
            return clean({"double": x * 2, "triple": x * 3, "halve": x / 2, "square": x * x, "cube": x ** 3}[m.group(1)]), False, None
        m = re.fullmatch(r"(?:split|cut) (.+?) in half|half (?:of )?(.+)", low)
        if m:
            x = as_num(self.ref_or_np(next(g for g in m.groups() if g)))
            return clean(x / 2), False, None
        m = re.fullmatch(r"(?:multiply|times) (?:the )?(first (?:two|three|\d) (?:numbers|elements|items|values)(?: (?:in|of) .+)?)(?: together)?", low)
        if m:
            t = sl(m, 1)
            if not re.search(r" (?:in|of) ", t):
                t += " of the list"
            lst = self.np(t)
            out = 1
            for x in lst:
                out *= x
            return out, False, None
        # word transformations
        m = (re.fullmatch(r"(?:reverse|flip) (.+)", low) or re.fullmatch(r"(?:spell|write|say|give|put|show|print|type) (.+?) (?:backwards?|in reverse|reversed)", low))
        if m:
            x = self.ref_or_np(sl(m, 1))
            return (x[::-1] if isinstance(x, list) else str(x)[::-1].lower()), True, None
        m = re.fullmatch(r"(?:spell|write|say|give|express|put)(?: out)? (.+?)(?: out)? (?:as|in) (?:a )?(?:words?|english)|(?:spell|write) out (.+)", low)
        if m:
            x = self.ref_or_np(next(g for g in m.groups() if g))
            if not is_num(x):
                raise Fail("not a number")
            return words(as_num(x)), True, None
        m = re.fullmatch(r"(?:write|spell|say|put) (.+?) in (?:capitals|capital letters|upper ?case|caps)", low)
        if m:
            return str(self.ref_or_np(sl(m, 1))).upper(), True, None
        if re.fullmatch(r"what (?:do|did|would) you get|what is (?:the result|that|it|the answer)|and\?|what does that (?:give|make)|what do you (?:conclude|think|say)|what is left", low):
            return self.last(), True, None
        # plain value questions
        m = re.fullmatch(r"(?:what|which|who)(?:'s| is| are| was| would be| will be| do you get(?: for| from)?) (.+)", low)
        if m:
            return self.np(sl(m, 1)), True, None
        w = low.split(" ", 1)[0]
        if not re.match(asks.OPV, w) and set(neighbors().get(w, [])[:8]) & {"find", "calculate", "compute", "determine", "give", "take", "pick", "choose", "select"}:
            low = "find" + low[len(w):]           # an unfamiliar verb whose neighbours are value verbs
            q = "find" + q[len(w):]
        m = re.fullmatch(r"(?:count|compute|calculate|find|work out|figure out|get|take|use|start with|start from|evaluate|give|think of|consider|remember|determine|(pick|choose|select|name|write|say)) (.+)", low)
        if m:
            return self.np(sl(m, 2)), bool(tell or m.group(1)), None
        return self.np(q), True, None

    def ref_or_word(self, t):
        low = t.strip().lower()
        if re.fullmatch(r"(?:it|that|this|that one|the result|that result|the answer|that answer)", low):
            return self.last()
        return self.word_np(t)

    def word_np(self, t):
        try:
            return self.np(t)
        except Fail:
            t = t.strip().strip("?.!,;:'\"")
            if re.fullmatch(r"[A-Za-z]+(?:-[A-Za-z]+)?", t) and t.lower() not in ("it", "that", "this", "them", "those", "result", "answer"):
                return t
            raise

    def ref_or_np(self, t):
        t = t.strip()
        low = t.lower()
        if re.fullmatch(r"(?:it|that|this|that one|the result|that result|the answer|that answer)", low):
            return self.last()
        return self.np(t)


CONTEXT = [
    r"^\s*\[.*\]\s*(?:->|→|=>)",                                     # list examples
    r"\b(?:always )?tells? the truth or (?:always )?lies?\b",          # puzzle preamble
    r"^\s*(?:two|three|four|five|\d) (?:people|persons|friends|players|suspects)\s*:",
    r"^\s*[A-Z][a-z]+ (?:always )?(?:tells the truth|lies|is a liar|is honest)\s*[.!]?$",
    r"^\s*[A-Z][a-z]+ says\b",
    r"^\s*I (?:say|said|claim|tell you)\b(?:.*)(?:truth|lie|liar|honest)",
    r"^\s*(?:learn|here is|here's|look at|consider) (?:this|the|a) (?:rule|pattern|example)s?\b.*?:?\s*$",
]


def split_clauses(q):
    prot = re.sub(r"\[[^\]]*\]", lambda m: m.group(0).replace(",", "\u0001"), q.strip())
    prot = re.sub(r"(?<=\d),(?=\d{3}\b)", "", prot)
    prot = re.sub(r":\s*([a-z-]+(?:,\s*[a-z-]+)+,?\s*(?:or|and)\s+[a-z-]+)", lambda m: ": " + m.group(1).replace(",", "\u0002").replace(" or ", " \u0003 ").replace(" and ", " \u0004 "), prot)
    prot = re.sub(r"\b([a-z-]+(?:,\s*[a-z-]+)+,?\s*(?:or|and)\s+[a-z-]+)\b(?=[,?.!:]|\s+(?:pick|choose|which|select))", lambda m: m.group(1).replace(",", "\u0002").replace(" or ", " \u0003 ").replace(" and ", " \u0004 "), prot)
    verbs = r"(?:add|subtract|multiply|divide|double|triple|halve|square|cube|count|tell|say|write|spell|reverse|give|take|is|check|find|apply|sum|work|what|how|which|who|where|turn|convert|put|then|let|pick|choose|use|report|state|show|whether)"
    prot = re.sub(r"\s*(?:->|→|=>)\s*", ". ", prot)
    parts = re.split(r"(?<=[.?!;])\s+|\s+(?=what do you get\b)|:\s*(?=(?:what|how|which|is)\b)|,\s*(?:and\s+)?(?:then\s+)?(?=" + verbs + r"\b)|\s+(?:and then|then|and)\s+(?=" + verbs + r"\b)|,\s*and\s+(?=(?:the (?:sum|number|digit|count|total|product|digits)|its|their)\b)", prot, flags=re.I)
    out = []
    for p in parts:
        if p and p.strip():
            out.append(p.replace("\u0001", ",").replace("\u0002", ",").replace("\u0003", "or").replace("\u0004", "and").strip())
    return out


import json, pathlib
LEX = json.loads((pathlib.Path(__file__).parent / "learned_lexicon.json").read_text())
N_ = lambda v: as_num(v) if is_num(v) else None
RUNW = r"^(?:(?:multiply|times|divide)(?: it| that| the result)? by|(?:add|plus)(?! up\b| the results?\b| them\b| all\b)|subtract|minus|take away|take off) "
RUN = [(r"(?:then |take |what is |count )?(?:the |its )?(?:letter count|number of letters|length|letters)", lambda v: letters(v)),
       (r"(?:then |take |what is |count )?(?:the |its )?(?:vowel count|number of vowels|vowels)(?: in it)?", lambda v: sum(c in "aeiou" for c in str(v).lower())),
       (r"(?:then |take )?(?:the )?digit sum", lambda v: sum(int(c) for c in show(N_(v)) if c.isdigit())),
       (r"(?:then )?count (?:how many times )?(?:the letter )?['\"]?([a-z])['\"]?(?:'s|s)?(?: appears?)?(?: in it)?", lambda v, c: str(v).lower().count(c)),
       (r"squared?", lambda v: N_(v) ** 2), (r"cubed?", lambda v: N_(v) ** 3), (r"doubled?", lambda v: N_(v) * 2), (r"halved?", lambda v: N_(v) / 2),
       (r"\+\s*((?:(?! to ).)+)", lambda v, a: N_(v) + a), (r"[-−]\s*((?:(?! from ).)+)", lambda v, a: N_(v) - a), (r"[x×*]\s*(.+)", lambda v, a: N_(v) * a), (r"/\s*(.+)", lambda v, a: N_(v) / a),
       (r"(?:then )?(?:in words|as a word|spelled out|written out)", lambda v: words(N_(v)) if N_(v) is not None else None),
       (r"(?:in )?(?:all )?(?:caps|capitals|upper ?case)", lambda v: str(v).upper()), (r"reversed|backwards", lambda v: str(v)[::-1].lower())]
LAST_FAIL = [None]
LAST_VALUES, LAST_PARTS = [], [0]


def run(question, state, story, tool, demos, text, story_re=None, fact_res=(), prev=(), names=()):
    LAST_FAIL[0] = None
    fl = Flow(state, story, tool, demos, text)
    fl.hist = list(prev)
    outs = []
    used = 0
    for cl in split_clauses(question):
        if any(re.search(p, cl, 0 if i in (3, 4) else re.I) for i, p in enumerate(CONTEXT)):
            continue
        if story_re is not None and story_re.match(cl) and not cl.rstrip().endswith("?") and not re.match(r"(?:what|where|who|which|how|is|does|do|are)\b", cl, re.I):
            continue
        if any(re.search(p, cl, 0 if k in ("name", "home", "origin") else re.I) for p, k in fact_res) and not re.search(r"\b(?:what|how|which|who|where|count|multiply|add|subtract)\b", cl, re.I):
            continue
        if re.fullmatch(r"\W*(?:thanks|thank you|ok(?:ay)?|cool|great|hi|hello|hey)\W*", cl, re.I):
            continue
        cl = re.sub(r"^\W*(?:\(?\d\)|\d\.|q\d?:|first(?:ly)?,|second(?:ly)?,|third(?:ly)?,|finally,)\s*", "", cl, flags=re.I)
        try:
            v, is_out, verdict = fl.clause(cl)
        except (Fail, TypeError, ValueError, ZeroDivisionError, AttributeError, IndexError, KeyError) as e:
            err = f"{cl!r}: {type(e).__name__} {e}"
            for m in re.finditer(r"(?<=[\s:,(-])" + asks.ANCHOR + r"|(?<=:\s)", cl, re.I):    # a preamble before the request
                try:
                    if not asks.filler(cl[:m.start()]):
                        continue          # the dropped part must ask for nothing itself
                    v, is_out, verdict = fl.clause(cl[m.start():])
                    break
                except (Fail, TypeError, ValueError, ZeroDivisionError, AttributeError, IndexError, KeyError):
                    pass
            else:
                if asks.filler(cl):
                    continue
                LAST_FAIL[0] = err
                return None
        if verdict == "__skip__":
            continue
        if v is None and verdict is None:
            return None
        used += 1
        if v is not None:
            fl.hist.append(clean(v) if isinstance(v, float) else v)
        outs.append((show(v) if v is not None else None, is_out, verdict, len(fl.hist) - 1 if v is not None else None))
    if not outs:
        return None
    # report: every verdict, the answers to questions along the way, and the final value
    parts = []
    LAST_VALUES[:] = fl.hist[len(prev):]
    LAST_PARTS[0] = 0                   # how many answers were given, for the caller's completeness check
    for k, (v, is_out, verdict, i) in enumerate(outs):
        last = k == len(outs) - 1
        LAST_PARTS[0] += bool(verdict or last or is_out or i not in fl.used)
        if verdict:
            parts.append(verdict)
        elif last or is_out or i not in fl.used:
            nxt = outs[k + 1][2] if k + 1 < len(outs) else None
            if v is not None and v not in parts and not (nxt and nxt.startswith(v + " ")):
                parts.append(v)
    return "; ".join(parts) + "." if parts else None
