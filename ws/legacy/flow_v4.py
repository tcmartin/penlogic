"""PenLogic value grammar as of workspace-freeze-4 (flow.py before the learn-freeze-7 merge), kept as the
workspace's primary grammar; the merged value-search parser (flow.py / spot.py) is a second candidate.
Copied unchanged except: imports the v4 pipeline, and shares flow.Fail."""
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

from ws.legacy.pipeline_v4 import Ctx, words, as_num, clean, parse_date, neighbors, NUMW, MON


NEG = ("hate", "dislike", "detest", "loathe", "can't stand", "cannot stand", "don't like")
POS = ("like", "love", "enjoy", "adore", "prefer")


from flow import Fail  # one exception class for the whole system




NUMWORD = {w: i for i, w in enumerate(NUMW)}
NUMWORD.update({"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "a hundred": 100, "one hundred": 100})

REFTYPE = {
    "place": str, "room": str, "location": str, "weekday": str, "day": str, "word": str, "name": str,
    "synonym": str, "one": None, "answer": None, "result": None, "value": None, "outcome": None,
    "number": "num", "count": "num", "total": "num", "sum": "num", "figure": "num", "amount": "num",
    "product": "num", "difference": "num", "list": list, "nickname": str, "letters": None,
    "cube": "num", "square": "num", "double": "num", "half": "num", "quotient": "num", "remainder": "num",
}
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
        self.text = text

    # ---------------------------------------------------------------- references
    def last(self, kind=None):
        for v in reversed(self.hist):
            if kind is None:
                return v
            if kind == "num" and is_num(v):
                return as_num(v)
            if kind is str and isinstance(v, str) and not re.fullmatch(r"-?\d+(?:\.\d+)?", v.strip()):
                return v
            if kind is list and isinstance(v, list):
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
        low = s.lower()
        if re.fullmatch(r"(?:the|that) (?:sum|total)", low):
            v = self.last()
            return sum(v) if isinstance(v, list) else self.last("num")
        if re.fullmatch(r"what (?:you|we) (?:get|got|have|end up with)|what(?: is|'s) left", low):
            return self.last()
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
        if re.fullmatch(r"[\d\s+\-*/x×().]+", low) and re.search(r"\d\s*[-+*/x×]\s*[\d(]", low):
            v = self.c.arithmetic(low)
            if v is None:
                raise Fail("bad arithmetic")
            return v
        m = re.fullmatch(r"(?:the list )?\[(.*)\]", s)
        if m:
            return [as_num(self.np(x)) for x in m.group(1).split(",") if x.strip()] if m.group(1).strip() else []
        m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", low)
        if m:
            return date(*map(int, m.groups()))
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
        if re.fullmatch(r"(?:the|that) (?:sum|total)", low):
            v = self.last()
            if isinstance(v, list):
                return sum(v)
            return self.last("num")
        m = re.fullmatch(r"(.+?)\s*\((.+)\)", s)
        if m:
            try:
                return self.np(m.group(2))
            except Fail:
                pass
        for f in (self.memory, self.unary, self.story, self.listrule, self.toolref, self.logicref, self.binary):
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
        m = re.fullmatch(r"my (?:favou?rite|fave) (\w+(?: \w+)?)", low)
        if m:
            fav = f.get("favorite", {})
            if m.group(1) not in fav:
                raise Fail("no such favourite")
            v = fav[m.group(1)]
            return as_num(v) if is_num(v) else v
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
            (r"(?:the )?(?:number|count) of (?:letters|characters) (?:in|of) " + X + "|(?:the )?letters in " + X + "|(?:the )?length of " + X, lambda v: letters(v)),
            (POSS.replace("(?:", "(", 1) + r" (?:number of )?(?:letters|length|letter count)", None),
            (r"(?:the )?(?:number|count) of vowels (?:in|of) " + X + "|(?:the )?vowels in " + X, lambda v: sum(ch in "aeiou" for ch in str(v).lower())),
            (r"(?:the )?(?:sum|total) of (?:the |all )?digits (?:in|of) " + X + "|(?:the )?digit sum of " + X, lambda v: sum(int(ch) for ch in show(as_num(v)) if ch.isdigit())),
            (r"(?:the )?(?:sum|total) of " + X, lambda v: sum(v) if isinstance(v, list) else None),
            (r"(?:the )?(?:largest|biggest|maximum|highest|max|best|top) (?:number |value |one |entry )?(?:in|of) " + X, lambda v: max(v) if isinstance(v, list) else None),
            (r"(?:the )?(?:smallest|minimum|lowest|min|worst) (?:number |value |one |entry )?(?:in|of) " + X, lambda v: min(v) if isinstance(v, list) else None),
            (r"(?:the )?first (?:number|element|item|value|entry|one) (?:in|of) " + X, lambda v: v[0] if isinstance(v, list) and v else None),
            (r"(?:the )?last (?:number|element|item|value|entry|one) (?:in|of) " + X, lambda v: v[-1] if isinstance(v, list) and v else None),
            (X + r",? (?:spelled|spelt|written|read) (?:backwards?|in reverse)|" + X + r" reversed", lambda v: str(v)[::-1].lower() if not isinstance(v, list) else v[::-1]),
            (X + r" in (?:capitals|capital letters|upper ?case|caps)", lambda v: str(v).upper()),
            (X + r",? (?:as a word|in words|written out(?: in words)?|spelled out)", lambda v: words(as_num(v)) if is_num(v) else None),
            (r"(?:the )?(?:weekday|day of the week) (?:of|for|on) " + X, lambda v: v.strftime("%A") if isinstance(v, date) else None),
        ]
        for pat, f in tries:
            m = re.fullmatch(pat, low)
            if not m:
                continue
            if f is None:            # "its letters"
                ref = {"its": None, "their": None, "his": None, "her": None}.get(m.group(1), None)
                return letters(self.last(str) if m.group(1) not in ("its", "their") else self.last())
            g = next(x for x in m.groups() if x is not None)
            start = low.index(g)
            try:
                v = f(self.np(s[start:start + len(g)]))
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

    def story(self, s, low):
        m = (re.fullmatch(r"(?:the )?(?:place|room|location|spot) (?:where )?(.+?) (?:is|ended up|ends up|was left)(?: in| at)?(?: now)?", low)
             or re.fullmatch(r"where (.+?) (?:is|ended up|ends up)(?: now)?", low)
             or re.fullmatch(r"(?:the )?(?:place|room|location) (?:with|containing|holding|that has) (.+)", low))
        if m:
            what = self.np_or_text(s[m.start(1):m.end(1)])
            return self.where(what)
        m = re.fullmatch(r"(?:the (?:person|one) (?:who (?:has|holds|is holding|is carrying|got)|holding|carrying)|who(?:ever)? (?:has|holds|is holding|got|is carrying)) (.+)", low)
        if m:
            what = self.np_or_text(s[m.start(1):m.end(1)])
            for p in self.people():
                got = self.ask(f"What is {p} carrying?")
                if got and str(what).lower().removeprefix("the ") in got.split(","):
                    return p
            raise Fail("nobody holds it")
        m = re.fullmatch(r"(?:the number of )?(?:objects|things|items) (\w+) (?:is|was) (?:carrying|holding)", low)
        if m:
            return as_num(self.ask(f"How many objects is {m.group(1).capitalize()} carrying?"))
        return None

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
        if words_ & {"plus", "minus", "times", "divided", "and", "over", "multiplied"}:
            return None
        fuzzy = [(len(k), v) for k, v in keys.items() if set(k.split()) <= words_ and len(words_ - set(k.split()) - FILLER) <= 3]
        if fuzzy:
            v = max(fuzzy)[1]
            if isinstance(v, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
                return date(*map(int, v.split("-")))
            return v
        d = self.derived(low, keys)
        if d is not None:
            return d
        # "the event", "the order": the tool's main object; take its date field if there is one
        noun = low.removeprefix("the ").removeprefix("that ")
        name = self.tool_name.lower()
        if re.fullmatch(r"\w+", noun) and (noun in name or noun in keys.get("name", "") if isinstance(keys.get("name"), str) else False or noun in name):
            for k, v in keys.items():
                if isinstance(v, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
                    return date(*map(int, v.split("-")))
        return None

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

    # ------------------------------------------------ truth-teller puzzles, solved by trying every assignment
    def puzzle(self):
        if hasattr(self, "_puzzle"):
            return self._puzzle
        me = self.facts.get("name", "Me")
        txt = re.sub(r"\bI say\b", me + " says", self.text)
        txt = re.sub(r"\bI (?:always )?(tell the truth|lie)\b", lambda m: me + (" tells the truth" if "truth" in m.group(1) else " lies"), txt)
        T = r"(always tells the truth|tells the truth|is telling the truth|is honest|is a truth-teller|always lies|lies|is lying|is a liar)"
        truthy = lambda w: "truth" in w or "honest" in w
        facts, claims, names = [], [], set()
        for m in re.finditer(r"\b([A-Z][a-z]+) " + T + r"\b", txt):
            if m.group(1) in ("Each", "Everyone", "Everybody", "Nobody", "Who", "Does", "Is"):
                continue
            facts.append((m.group(1), truthy(m.group(2))))
            names.add(m.group(1))
        for m in re.finditer(r"\b([A-Z][a-z]+) says(?: that)? ([A-Z][a-z]+) " + T + r"\b", txt):
            claims.append((m.group(1), m.group(2), truthy(m.group(3))))
            names |= {m.group(1), m.group(2)}
        facts = [(a, t) for a, t in facts if not any(a == c[1] for c in claims) or (a, t) in [(x, y) for x, y in facts]]
        # statements that are only the content of a claim are not facts
        claimed = {(c[1], c[2]) for c in claims}
        plain = []
        for m in re.finditer(r"(?:^|[.!?]\s+)([A-Z][a-z]+) " + T + r"\b", txt):
            plain.append((m.group(1), truthy(m.group(2))))
        for k, v in (self.tool or {}).items():
            if k.lower() in ("honest", "truthful", "truth_teller", "truthteller") and isinstance(v, str):
                plain.append((v, True))
            if k.lower() in ("liar", "dishonest") and isinstance(v, str):
                plain.append((v, False))
        if me in names and not any(a == me for a, _ in plain):
            plain.append((me, True))      # the person typing is taken at their word
        names = sorted(names | {a for a, _ in plain})
        if not names or not (claims or plain):
            self._puzzle = None
            return None
        sols = []
        for bits in range(1 << len(names)):
            val = {n: bool(bits >> i & 1) for i, n in enumerate(names)}
            if all(val[a] == t for a, t in plain) and all(val[a] == (val[b] == t) for a, b, t in claims):
                sols.append(val)
        self._puzzle = sols[0] if len(sols) == 1 else None
        return self._puzzle

    def puzzle_q(self, low):
        sol = self.puzzle()
        if sol is None:
            return None
        m = re.fullmatch(r"(?:is|does|do) (\w+) (?:telling the truth|tell the truth|honest|a truth-teller|lying|lie|a liar)", low)
        if m:
            who = self.facts.get("name", "Me") if m.group(1) in ("i",) else m.group(1).capitalize()
            if who not in sol:
                return None
            t = sol[who] if re.search(r"truth|honest", low) else not sol[who]
            return "yes" if t else "no"
        m = re.fullmatch(r"how many (?:of them |of the \w+ |people |of (.+?) )?(?:tell the truth|are honest|are truth-tellers|lie|are liars|are lying|are telling the truth)|count (?:the )?(truth-tellers|liars|honest (?:people|ones)|people who (?:lie|tell the truth))|(?:the )?number of (truth-tellers|liars|honest people)", low)
        if m:
            group = [n.strip().capitalize() for n in re.split(r",\s*(?:and\s+)?|\s+and\s+", m.group(1))] if m.group(1) else list(sol)
            if any(g not in sol for g in group):
                return None
            want_truth = bool(re.search(r"truth|honest", low))
            return sum(sol[g] == want_truth for g in group)
        return None

    def logicref(self, s, low):
        m = re.fullmatch(r"(?:the name of )?(?:the )?(liar|honest one|honest person|truth-teller|truthful one|(?:person|one) who (?:is lying|lies|is telling the truth|tells the truth|is honest)|whoever (?:is lying|lies|is telling the truth|tells the truth|is honest))(?:'s name)?", low)
        if m and self.puzzle():
            want = bool(re.search(r"truth|honest", m.group(1)))
            who = [n for n, t in self.puzzle().items() if t == want]
            if len(who) == 1:
                return who[0]
        return None

    def binary(self, s, low):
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
            if s > score:
                best, score = o, s
        if score <= 0:
            raise Fail("no synonym evidence")
        return best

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
        s = raw.strip().rstrip("?.!").strip()
        m = re.search(r",?\s*(?:if|given that|assuming) i(?:'m| am) (\d+)(?: years old)?", s, re.I)
        if m:
            self.facts["age"] = f"{m.group(1)} years old"
            s = s[:m.start()] + s[m.end():]
            raw = s
        s = re.sub(r"^(?:(?:and|then|also)\s+)?(?:tell me|give me|say|let me know)\s+(?=how|what|which|the)", "", s, flags=re.I)
        for pat, f in self.POSTFIX:
            m = re.search(pat, s, re.I)
            if m and m.start() > 0 and re.match(r"(?:how many|what|which|count|the|where)\b", s, re.I):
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
        m = re.search(r",?\s*(?:if|given that|assuming) i(?:'m| am) (\d+)(?: years old)?", s, re.I)
        if m:
            self.facts["age"] = f"{m.group(1)} years old"
            s = s[:m.start()] + s[m.end():]
        s = re.sub(r"^if you\s+", "", s, flags=re.I)
        s = re.sub(r"\b(it|that|what|who|where|there|here)'s\b", r"\1 is", s, flags=re.I)
        s = re.sub(r",?\s*ignoring (?:spaces|hyphens|punctuation)(?:,? (?:and|or) (?:spaces|hyphens|punctuation))*", "", s, flags=re.I)
        s = re.sub(r"^(?:what do you get|what would you get|what is the result) (?:if|when) you\s+", "", s, flags=re.I)
        s = re.sub(r"^(?:using|with) (?:the same|that|this|the) rule on (.+?),\s*", r"apply the rule to \1, ", s, flags=re.I)
        s = re.sub(r"^(?:(?:and|then|also|so|now|finally|next|ok(?:ay)?|after that|lastly|please|plus|oh)\b[,\s]*)+", "", s, flags=re.I)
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
        # logic puzzle questions
        pq = self.puzzle_q(low)
        if pq is not None:
            return pq, True, None
        m = re.fullmatch(r"(?:is|does) (\w+) (?:telling the truth|tell the truth|lying|lie|honest|a liar)", low)
        if m:
            v = self.c.logic(low + "?")
            if v is None:
                raise Fail("logic")
            return v, True, None
        # synonym choice
        m = (re.fullmatch(r"which (?:one )?of (.+?) (?:is|means) (?:a synonym (?:of|for)|the same as|similar to) (.+)", low)
             or re.fullmatch(r"which (?:word|option|one) (?:means|is a synonym (?:of|for)) (.+?)[:,]? (?:from |among |out of )?(.+)", low)
             or re.fullmatch(r"(?:pick|choose|select|find|which is) (?:the |a )?(?:synonym (?:of|for)|word (?:that means|meaning)) (.+?),? (?:out of|from|among|in)(?: this list| these| the list| the options)?:? (.+)", low)
             or re.fullmatch(r"(?:from|out of|among) (.+?),? (?:pick|choose|select|find|which is) (?:the |a )?(?:synonym (?:of|for)|word (?:that means|meaning)) (.+)", low))
        if m:
            a, b = sl(m, 1), sl(m, 2)
            if m.re.pattern.startswith("which (?:one )?of") or m.re.pattern.startswith("(?:from"):
                opts_t, target_t = a, b
            else:
                target_t, opts_t = a, b
            mm = re.fullmatch(r"(.+?)[:,]\s*(.+)", target_t) if m.re.pattern.startswith("which (?:one )?of") else None
            if m.re.pattern.startswith("which (?:one )?of") and ":" in b:
                target_t, opts_t = b.split(":", 1)[0], b.split(":", 1)[1]
            target = self.np(target_t)
            choice = self.pick_synonym(target, self.options(opts_t))
            return choice, True, None
        # counting questions
        m = (re.fullmatch(r"how many letters (?:are )?(?:there )?(?:in|does|do) (.+?)(?: (?:have|has|contain|contains))?", low)
             or re.fullmatch(r"how long is (.+)", low)
             or re.fullmatch(r"(?:count )?(?:the )?(?:number of )?letters (?:in|of) (.+)", low)
             or re.fullmatch(r"count (?:the letters|how many letters) (?:in )?(.+?)(?: (?:has|have))?", low))
        if m:
            return letters(self.ref_or_word(sl(m, 1))), True, None
        m = re.fullmatch(r"(?:count )?(?:its|their|his|her) letters|how many letters (?:it|that|that word|that name|that place|that weekday|the word|the name) (?:has|have|contains)", low)
        if m:
            return letters(self.last(str)), True, None
        m = (re.fullmatch(r"how many vowels (?:are )?(?:there )?(?:in|does|do) (.+?)(?: (?:have|has|contain|contains))?", low)
             or re.fullmatch(r"count (?:the )?vowels (?:in )?(.+)", low))
        if m:
            return sum(ch in "aeiou" for ch in str(self.ref_or_word(sl(m, 1))).lower()), True, None
        m = (re.fullmatch(r"how many (?:times does )?(?:the letter )?['\"]?([a-z])['\"]?(?:'s|s)? (?:are |appear |appears |occur |show up )?(?:are )?(?:there )?in (.+)", low)
             or re.fullmatch(r"how many ['\"]?([a-z])['\"]?(?:'s|s) (?:does|do) (.+?) (?:have|has|contain)", low)
             or re.fullmatch(r"count (?:the )?(?:letter )?['\"]?([a-z])['\"]?(?:'s|s)? in (.+)", low)
             or re.fullmatch(r"count (?:how many )?(?:times )?(?:the letter )?['\"]?([a-z])['\"]? (?:appears )?in (.+)", low))
        if m:
            return str(self.ref_or_word(sl(m, 2))).lower().count(m.group(1)), True, None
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
        m = re.fullmatch(r"how many (?:objects|things|items) (?:is|does) (\w+) (?:carrying|holding|have|carry|hold)", low)
        if m:
            return as_num(self.ask(f"How many objects is {m.group(1).capitalize()} carrying?")), True, None
        m = re.fullmatch(r"how many (?:people|persons) (?:are )?(?:in|at) (?:the )?(\w+)", low)
        if m:
            return sum(self.ask(f"Where is {p}?") == m.group(1) for p in self.people()), True, None
        # dates
        m = (re.fullmatch(r"(?:what|which) (?:day of the week|weekday|day) (?:is|was|will be|does|did|falls?) (.+?)(?: (?:on|fall on|falls on|land on|be))?(?: in (\d{4}))?", low)
             or re.fullmatch(r"(?:find |get |work out )?(?:the )?(?:weekday|day of the week) (?:of|for) (.+?)(?: in (\d{4}))?", low))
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
        m = re.fullmatch(r"(?:add up|sum|total(?: up)?) (?:the |all )?digits (?:of|in) (.+)|(?:take|find|get|compute|work out) the digit sum of (.+)", low)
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
        V = r"(.+?)"
        arith = [
            (r"(?:multiply|times) " + V + r" (?:by|and|with) " + V, lambda a, b: a * b, False),
            (r"divide " + V + r" by " + V, lambda a, b: a / b, False),
            (r"add " + V + r" to " + V, lambda a, b: b + a, False),
            (r"subtract " + V + r" from " + V, lambda a, b: b - a, False),
            (r"(?:multiply|times)(?: (?:it|that|this|the result|the count|the number|the total|that number|that count|the sum))? by " + V, lambda c, b: c * b, True),
            (r"divide(?: (?:it|that|this|the result|the count|the number|the total|that number|the sum))? by " + V, lambda c, b: c / b, True),
            (r"(?:add|plus) (?!up\b|the results?\b|them\b|all\b)" + V + r"(?: to (?:it|that|this|the result|the count|the number|the total|that number|the sum))?", lambda c, b: c + b, True),
            (r"(?:subtract|minus|take away|take off) " + V + r"(?: from (?:it|that|this|the result|the count|the number|the total|that number|the sum))?", lambda c, b: c - b, True),
        ]
        for pat, f, running in arith:
            m = re.fullmatch(pat, low)
            if not m:
                continue
            if running:
                c = self.last("num")
                b = as_num(self.np(sl(m, 1)))
                if b is None:
                    raise Fail("arithmetic on non-number")
                return clean(f(c, b)), False, None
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
        m = (re.fullmatch(r"(?:reverse|flip) (.+)", low) or re.fullmatch(r"(?:spell|write|say) (.+?) (?:backwards?|in reverse|reversed)", low))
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
        if re.fullmatch(r"what (?:do|did|would) you get|what is (?:the result|that|it|the answer)|and\?|what does that (?:give|make)", low):
            return self.last(), True, None
        # plain value questions
        m = re.fullmatch(r"(?:what|which|who)(?:'s| is| are| was| would be| will be| do you get(?: for| from)?) (.+)", low)
        if m:
            return self.np(sl(m, 1)), True, None
        m = re.fullmatch(r"(?:count|compute|calculate|find|work out|figure out|get|take|use|start with|evaluate|give|take) (.+)", low)
        if m:
            return self.np(sl(m, 1)), bool(tell), None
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
            if re.fullmatch(r"[A-Za-z]+(?:-[A-Za-z]+)?", t):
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
    parts = re.split(r"(?<=[.?!;])\s+|:\s*(?=(?:what|how|which|is)\b)|,\s*(?:and\s+)?(?:then\s+)?(?=" + verbs + r"\b)|\s+(?:and then|then|and)\s+(?=" + verbs + r"\b)|,\s*and\s+(?=(?:the (?:sum|number|digit|count|total|product|digits)|its|their)\b)", prot, flags=re.I)
    out = []
    for p in parts:
        if p and p.strip():
            out.append(p.replace("\u0001", ",").replace("\u0002", ",").replace("\u0003", "or").replace("\u0004", "and").strip())
    return out


LAST_FAIL = [None]


def run(question, state, story, tool, demos, text, story_re=None, fact_res=()):
    LAST_FAIL[0] = None
    fl = Flow(state, story, tool, demos, text)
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
        try:
            v, is_out, verdict = fl.clause(cl)
        except Fail as e:
            LAST_FAIL[0] = f"{cl!r}: {e}"
            return None
        except (TypeError, ValueError, ZeroDivisionError, AttributeError, IndexError, KeyError) as e:
            LAST_FAIL[0] = f"{cl!r}: {type(e).__name__} {e}"
            return None
        if verdict == "__skip__":
            continue
        if v is None and verdict is None:
            return None
        used += 1
        if v is not None:
            fl.hist.append(clean(v) if isinstance(v, float) else v)
        outs.append((show(v) if v is not None else None, is_out, verdict))
    if not outs:
        return None
    # report: every verdict, the answers to questions along the way, and the final value
    parts = []
    for k, (v, is_out, verdict) in enumerate(outs):
        last = k == len(outs) - 1
        if verdict:
            parts.append(verdict)
        elif last or is_out:
            nxt = outs[k + 1][2] if k + 1 < len(outs) else None
            if v is not None and v not in parts and not (nxt and nxt.startswith(v + " ")):
                parts.append(v)
    return "; ".join(parts) + "." if parts else None
