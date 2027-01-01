"""The span chart: read a phrase no rule reads by combining spans that resolve to values.

LLM-MECHANISMS.md, mechanism 4 (dynamic programming). For a phrase the grammar and the operations
failed on, every span the phrase could split into is resolved once per request and memoised (keyed by
the span and the blackboard's version, so a span that failed earlier is retried after the board gains
entries). A small typed operator grammar then combines resolved spans: "add up X and Y", "X times Y",
"are there more X than Y", "the sum of the numbers in X", "is X a multiple of Y". Every way of
splitting the phrase that type-checks is computed; if the readings disagree the chart refuses.

Spans resolve, in order, as: a literal (number, $ amount, percentage, number word, quoted word), a
reference to an earlier result ("it", "that", "the result"), the blackboard (content-addressable
retrieval, ws/board.py), or the full grammar (flow plus workspace operations) with the chart itself
switched off inside, so it cannot recurse.
"""
import math, re
from flow import Fail, is_num, show, letters
from pipeline import as_num, words as num_words
from ws.core import Grid, Program, kind_of

NUMWORD = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                       "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
NUMWORD.update({"a dozen": 12, "dozen": 12, "a hundred": 100, "hundred": 100, "thirty": 30, "forty": 40, "fifty": 50})
TRIM = r"^(?:(?:and|then|now|so|also|please|finally|next|ok|okay|well)\b[,\s]*)+|[,\s]+(?:please|for me|together|now)$"


def clean(s):
    s = s.strip().strip("?.!,;:").strip()
    s = re.sub(TRIM, "", s, flags=re.I).strip()
    return s


def literal(s):
    low = s.lower().strip()
    m = re.fullmatch(r"(?:the number |the value )?\$?\s*(-?\d[\d,]*(?:\.\d+)?)\s*(%|percent| dollars?| cents?| points?| units?| days?)?", low)
    if m:
        v = as_num(m.group(1).replace(",", ""))
        return v
    m = re.fullmatch(r"(?:the number )?([a-z]+(?: [a-z]+)?)", low)
    if m and m.group(1) in NUMWORD:
        return NUMWORD[m.group(1)]
    m = re.fullmatch(r"(?:the word )?['\"‘“]([^'\"’”]+)['\"’”]", s.strip())
    if m:
        return m.group(1)
    return None


REF = re.compile(r"(?:it|that|this|that many|so many|this many|that much|the result|the answer|that result|that answer|that number|this number|the number|"
                 r"that sum|the sum|that total|the total|that amount|the amount|that value|the value|that product|"
                 r"the product|that difference|the difference|what you get|what you got)")


def resolve(ws, s, want=None):
    """A value for span s, or None. Memoised per request and board version."""
    s = clean(s)
    if not s or len(s.split()) > 14:
        return None
    key = (s.lower(), want, ws.board.version if ws.board else 0)
    memo = ws.chart_memo
    if key in memo:
        return memo[key]
    memo[key] = None                           # cycle guard
    v = _resolve(ws, s, want)
    if want == "number" and not is_num(v):
        v = None
    if want == "list" and not isinstance(v, list):
        v = None
    memo[key] = v
    if v is not None:
        ws.stats["chart_span"] = ws.stats.get("chart_span", 0) + 1
    return v


def _resolve(ws, s, want):
    v = literal(s)
    if v is not None:
        return v
    if REF.fullmatch(s.lower()):
        try:
            return ws.flow.last("num") if want == "number" else ws.flow.last()
        except Fail:
            return None
    if ws.board is not None:
        v = ws.board.find(s, kind=want if want in ("number", "list", "word", "grid") else None)
        if v is not None:
            return v
    ws.chart_off += 1
    n = len(ws.trace)
    try:
        return ws.flow.np(s)
    except Exception:
        del ws.trace[n:]
        return None
    finally:
        ws.chart_off -= 1


# ---------------------------------------------------------------------------- operator grammar
def _num(f):
    def g(*xs):
        xs = [as_num(x) if is_num(x) else None for x in xs]
        if any(x is None for x in xs):
            return None
        return f(*xs)
    return g


def _int(f):
    def g(*xs):
        if not all(is_num(x) and float(as_num(x)).is_integer() for x in xs):
            return None
        return f(*[int(as_num(x)) for x in xs])
    return g


def _list(f):
    def g(x):
        if isinstance(x, str) and re.fullmatch(r"-?\d+", x):
            x = [int(c) for c in x.lstrip("-")]
        if not isinstance(x, list) or not all(is_num(v) for v in x):
            return None
        return f([as_num(v) for v in x])
    return g


def _tidy(v):
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


ADD = r"(?:add(?: up| together)?|sum(?: up)?|total(?: up)?|combine|put together) "
# binary templates: PREFIX X SEP Y SUFFIX -> f(X, Y); every occurrence of SEP is tried as the split
BINARY = [
    (ADD, r"and|with|plus|\+", r"(?: together| up)?", _num(lambda a, b: a + b)),
    (r"add ", r"to", "", _num(lambda a, b: a + b)),
    (r"(?:what is |what's )?(?:the )?(?:sum|total) of ", r"and|plus", "", _num(lambda a, b: a + b)),
    ("", r"plus|\+", "", _num(lambda a, b: a + b)),
    ("", r"and|with", r" (?:added|combined|put) together", _num(lambda a, b: a + b)),
    (r"multiply ", r"by|and|with|times", "", _num(lambda a, b: a * b)),
    ("", r"times|multiplied by|\*", "", _num(lambda a, b: a * b)),
    (r"(?:the )?product of ", r"and", "", _num(lambda a, b: a * b)),
    (r"subtract ", r"from", "", _num(lambda a, b: b - a)),
    (r"take (?:away )?", r"(?:away )?from", "", _num(lambda a, b: b - a)),
    ("", r"minus|-", "", _num(lambda a, b: a - b)),
    (r"(?:the )?difference between ", r"and", "", _num(lambda a, b: abs(a - b))),
    (r"divide ", r"by|into", "", _num(lambda a, b: a / b if b else None)),
    ("", r"divided by", "", _num(lambda a, b: a / b if b else None)),
    (r"(?:the )?(?:gcd|gcf|hcf|greatest common (?:divisor|factor)|highest common factor|largest common (?:divisor|factor)) (?:of|between|for) ",
     r"and", "", _int(math.gcd)),
    (r"(?:the )?(?:lcm|least common multiple|lowest common multiple|smallest common multiple) (?:of|between|for) ", r"and", "",
     _int(lambda a, b: a * b // math.gcd(a, b) if a and b else 0)),
    (r"(?:raise )?", r"to the power of|raised to(?: the power of)?|\^|to the", r"(?: power)?", _num(lambda a, b: a ** b if abs(b) < 20 else None)),
    (r"(?:the )?remainder (?:when|of) ", r"(?:is )?divided by", "", _int(lambda a, b: a % b if b else None)),
    ("", r"mod|modulo", "", _int(lambda a, b: a % b if b else None)),
    ("", r"percent of|% of", "", _num(lambda a, b: a * b / 100)),
    (r"(?:a |the )?(?:list|pair|sequence) (?:holding|of|containing|with|made (?:of|from)|that holds|that has) ", r"and", "",
     lambda a, b: [as_num(a), as_num(b)] if is_num(a) and is_num(b) else None),
]
UNARY = [
    (r"(?:double|twice) (?P<X>.+)|(?P<X2>.+) doubled", "number", _num(lambda a: 2 * a)),
    (r"(?:triple|three times) (?P<X>.+)|(?P<X2>.+) tripled", "number", _num(lambda a: 3 * a)),
    (r"(?:halve|half of|half) (?P<X>.+)|(?P<X2>.+) halved", "number", _num(lambda a: a / 2)),
    (r"(?:the )?square of (?P<X>.+)|(?P<X2>.+) squared", "number", _num(lambda a: a * a)),
    (r"(?:the )?cube of (?P<X>.+)|(?P<X2>.+) cubed", "number", _num(lambda a: a ** 3)),
    (r"(?:the )?square root of (?P<X>.+)", "number", _num(lambda a: math.isqrt(int(a)) if a >= 0 and a == int(a) and math.isqrt(int(a)) ** 2 == a else (a ** 0.5 if a >= 0 else None))),
    (r"(?:add up|sum up|sum|total|add together|add) (?:all )?(?:of )?(?P<X>.+)|(?:the )?(?:sum|total) of (?:all )?(?P<X2>.+)",
     "list", _list(sum)),
    (r"(?:the )?(?:number|count) of (?:nonzero|non-zero|coloured|colored|non-black) (?:numbers|cells|values|entries) (?:in|of) (?P<X>.+)|"
     r"how many (?:nonzero|non-zero|coloured|colored|non-black) (?:numbers|cells|values|entries) (?:are )?(?:there )?in (?P<X2>.+)",
     "list", _list(lambda l: sum(v != 0 for v in l))),
    (r"(?:the )?(?:number|count) of (?:numbers|cells|values|entries|items|elements) (?:in|of) (?P<X>.+)|"
     r"how many (?:numbers|cells|values|entries|items|elements) (?:are )?(?:there )?in (?P<X2>.+)", "list", _list(len)),
    (r"(?:the )?(?:largest|biggest|highest|greatest|maximum|max) (?:number|value)? ?(?:in|of) (?P<X>.+)", "list", _list(max)),
    (r"(?:the )?(?:smallest|lowest|least|minimum|min) (?:number|value)? ?(?:in|of) (?P<X>.+)", "list", _list(min)),
    (r"(?:the )?(?:average|mean) of (?P<X>.+)", "list", _list(lambda l: sum(l) / len(l) if l else None)),
    (r"(?P<X>.+?),? (?:in reverse(?: order)?|reversed|backwards?|the other way round)|reverse (?:the order of )?(?P<X2>.+)", None,
     lambda x: x[::-1] if isinstance(x, (list, str)) else None),
]


def _groups(m):
    d = {k.rstrip("0123456789"): v for k, v in m.groupdict().items() if v is not None}
    return d


def _splits(prefix, sep, suffix, s):
    """Every (X, Y) with s = PREFIX X SEP Y SUFFIX; each occurrence of SEP is a possible split."""
    m = re.match(prefix, s, re.I) if prefix else None
    if prefix and not m:
        return []
    start = m.end() if m else 0
    e = re.search(r"(?:" + suffix + r")$", s, re.I) if suffix else None
    if suffix and (not e or e.start() < start):
        return []
    end = e.start() if e else len(s)
    body = s[start:end]
    out = []
    for sm in re.finditer(r"(?:^|(?<=\s))(?:" + sep + r")(?=\s)", body, re.I):
        x, y = body[:sm.start()].strip(), body[sm.end():].strip()
        if x and y:
            out.append({"X": x, "Y": y})
    return out


def _nth_letters(ws, low):
    m = re.fullmatch(r"(?:the )?(first|last) (\w+) (?:letters|characters) (?:of|in|from) (.+)", low)
    if not m:
        return None
    n = literal(m.group(2))
    x = resolve(ws, m.group(3))
    if not isinstance(n, int) or not isinstance(x, str) or n <= 0:
        return None
    return x[:n] if m.group(1) == "first" else x[-n:]


_LT = None


def learned_templates():
    """Templates learned from verified development answers (ws/learn_templates.py), keyed by word bags."""
    global _LT
    if _LT is None:
        import json
        from pathlib import Path
        p = Path(__file__).parent / "templates_learned.json"
        _LT = {}
        if p.exists():
            from ws.learn_templates import BIN_OPS, UN_OPS
            for r in json.loads(p.read_text()):
                if len(r["from"]) < 2:
                    continue                  # one question can fit a template by coincidence; two agreeing cannot easily
                key = (r["kind"], frozenset(r["prefix"]), frozenset(r["sep"]), frozenset(r["suffix"]))
                _LT.setdefault(key, set()).add(r["op"])
            _LT = {k: (BIN_OPS if k[0] == "bin" else UN_OPS)[next(iter(v))] for k, v in _LT.items() if len(v) == 1}
    return _LT


def read_learned(ws, low):
    from ws.settings import on
    T = learned_templates() if on("learned_templates") else {}
    if not T:
        return []
    from ws.board import words_of
    toks = low.split()
    n = len(toks)
    bag = lambda a, b: frozenset(words_of(" ".join(toks[a:b])))
    vals = []
    for i in range(n):
        for j in range(i + 1, min(n, i + 9) + 1):
            pre, suf = bag(0, i), bag(j, n)
            f = T.get(("un", pre, frozenset(), suf))
            if f:
                a = resolve(ws, " ".join(toks[i:j]), "number")
                if a is not None:
                    v = f(as_num(a))
                    if v is not None:
                        vals.append(("learned", "un", _tidy(v)))
            for k in range(j + 1, n):
                sep = bag(j, k)
                for l in range(k + 1, min(n, k + 9) + 1):
                    f = T.get(("bin", pre, sep, bag(l, n)))
                    if not f:
                        continue
                    a, b = resolve(ws, " ".join(toks[i:j]), "number"), resolve(ws, " ".join(toks[k:l]), "number")
                    if a is not None and b is not None:
                        v = f(as_num(a), as_num(b))
                        if v is not None:
                            vals.append(("learned", "bin", _tidy(v)))
    return vals


def read(ws, phrase):
    """Value of a phrase by span combination, or None. Raises nothing."""
    s = clean(phrase)
    if not s or ws.chart_off or ws.board is None:
        return None
    key = ("read", s.lower(), ws.board.version)
    if key in ws.chart_memo:
        return ws.chart_memo[key]
    ws.chart_memo[key] = None
    low = s.lower()
    vals = []
    for pre, sep, suf, f in BINARY:
        for g in _splits(pre, sep, suf, low):
            a, b = resolve(ws, g["X"], "number"), resolve(ws, g["Y"], "number")
            if a is None or b is None:
                continue
            v = f(a, b)
            if v is not None:
                vals.append(("bin", sep[:12], _tidy(v)))
        if vals:
            break
    if not vals:
        vals = read_learned(ws, low)
    if not vals:
        v = _nth_letters(ws, low)
        if v is not None:
            vals.append(("letters", "nth", v))
    if not vals:
        for rx, want, f in UNARY:
            m = re.compile(rx + r"$", re.I).match(low)
            if not m:
                continue
            x = resolve(ws, _groups(m)["X"], want)
            if x is None:
                continue
            v = f(x)
            if v is not None:
                vals.append(("un", rx[:20], _tidy(v)))
                break
    out = None
    if vals and len({repr(v) for _, _, v in vals}) == 1:
        out = vals[0][2]
        ws.stats["chart_read"] = ws.stats.get("chart_read", 0) + 1
        ws.stats["chart_multi"] = ws.stats.get("chart_multi", 0) + (1 if len(vals) > 1 else 0)
        ws.trace.append(("chart", s, f"{vals[0][0]} -> {out!r} ({len(vals)} readings)"))
    elif vals:
        ws.trace.append(("chart", s, f"readings disagree: {[v for _, _, v in vals][:4]}"))
    ws.chart_memo[key] = out
    return out


# ---------------------------------------------------------------------------- clauses
CMP_MORE = r"more|greater|bigger|larger|higher|longer"
CMP_LESS = r"fewer|less|smaller|lower|shorter"


def _count(ws, s):
    """A count for 'circles' or 'red squares in the picture': the number itself, or the number of it."""
    v = resolve(ws, s, "number")
    if v is None:
        v = resolve(ws, "the number of " + clean(s), "number")
    return v


def clause(ws, raw):
    """(value, is_output, verdict) for a clause no rule reads, or None."""
    s = clean(raw)
    if not s or ws.board is None:
        return None
    low = s.lower()
    low = re.sub(r"^(?:(?:can|could|would) you(?: please)?|please|tell me|let me know|i'?d like to know|i want to know|"
                 r"work out|figure out|find out|check)\s+(?:whether |if )?", "", low)
    # comparisons of two quantities
    m = (re.fullmatch(rf"(?:are|is) there (?P<c>{CMP_MORE}|{CMP_LESS}) (?P<X>.+?) than (?P<Y>.+)", low)
         or re.fullmatch(rf"(?:does|do) (?:it|the \w+|this \w+) (?:have|show|contain) (?P<c>{CMP_MORE}|{CMP_LESS}) (?P<X>.+?) than (?P<Y>.+)", low)
         or re.fullmatch(rf"(?:is|are) (?P<X>.+?) (?P<c>{CMP_MORE}|{CMP_LESS}) than (?P<Y>.+)", low)
         or re.fullmatch(rf"(?:whether |if )?(?P<X>.+?) (?:is|are) (?P<c>{CMP_MORE}|{CMP_LESS}) than (?P<Y>.+)", low))
    if m:
        x, y = _count(ws, m.group("X")), _count(ws, m.group("Y"))
        if y is None:                              # "than triangles in this image": scope words on Y only
            y = _count(ws, m.group("Y"))
        if x is not None and y is not None:
            x, y = as_num(x), as_num(y)
            yes = x > y if re.fullmatch(CMP_MORE, m.group("c")) else x < y
            return x, False, f"{show(_tidy(x))} against {show(_tidy(y))}, so {'yes' if yes else 'no'}"
    m = re.fullmatch(r"(?:is|are) (?P<X>.+?) (?:equal to|the same as|as (?:big|large|many) as) (?P<Y>.+)|(?:are|is) (?P<X2>.+?) and (?P<Y2>.+?) (?:equal|the same)", low)
    if m:
        g = _groups(m)
        x, y = resolve(ws, g["X"], "number"), resolve(ws, g["Y"], "number")
        if x is not None and y is not None:
            yes = as_num(x) == as_num(y)
            return x, False, f"{show(_tidy(x))} and {show(_tidy(y))}, so {'yes' if yes else 'no'}"
    m = re.fullmatch(r"(?:is|whether|if) (?P<X>.+?) (?:is )?(?:an? )?(?P<p>even|odd|prime)(?: number)?(?: or (?:even|odd|not))?", low)
    if m:
        x = resolve(ws, m.group("X"), "number")
        if x is not None and float(as_num(x)).is_integer():
            n = int(as_num(x))
            if m.group("p") == "prime":
                yes = n > 1 and all(n % k for k in range(2, int(n ** 0.5) + 1))
                return n, False, f"{n} {'is' if yes else 'is not'} prime, so {'yes' if yes else 'no'}"
            return n, False, f"{n} is {'even' if n % 2 == 0 else 'odd'}"
    m = re.fullmatch(r"(?:is|whether|if|does|do) (?P<X>.+?) (?:is |are )?(?:an? )?(?:multiple of|divisible by|divide evenly by) (?P<Y>.+)", low)
    if m:
        x, y = resolve(ws, m.group("X"), "number"), resolve(ws, m.group("Y"), "number")
        if x is not None and y:
            yes = as_num(x) % as_num(y) == 0
            return x, False, f"{show(_tidy(x))} {'is' if yes else 'is not'} a multiple of {show(_tidy(y))}, so {'yes' if yes else 'no'}"
    m = re.fullmatch(r"which (?:one |number |value |of (?:the two|them|these|those|the two numbers) )?(?:is )?(?P<c>bigger|larger|greater|higher|more|smaller|lower|less)"
                     r"(?: (?:one|number))?(?:,? (?P<X>.+?) or (?P<Y>.+))?", low)
    if m:
        if m.group("X"):
            x, y = resolve(ws, m.group("X"), "number"), resolve(ws, m.group("Y"), "number")
        else:
            nums = [as_num(v) for v in ws.flow.hist if is_num(v)]
            x, y = (nums[-2], nums[-1]) if len(nums) >= 2 else (None, None)
        if x is not None and y is not None and as_num(x) != as_num(y):
            big = re.fullmatch(CMP_MORE + "|higher|greater|larger|bigger", m.group("c"))
            v = max(as_num(x), as_num(y)) if big else min(as_num(x), as_num(y))
            return _tidy(v), True, None
    m = re.fullmatch(r"how many rows and (?:how many )?columns (?:does|do|will|would) (?P<X>.+?) (?:have|has)|what (?:are|is) the (?:size|dimensions?|shape) of (?P<X2>.+)", low)
    if m:
        g = resolve(ws, _groups(m)["X"])
        if isinstance(g, tuple) and g and isinstance(g[0], tuple):
            return f"{len(g)} by {len(g[0])}", True, None
    # "what is X", "how many X", bare noun phrase, or an instruction read by the operator grammar
    m = re.fullmatch(r"(?:what|which) (?:is|are|was|were) (?P<X>.+)|what's (?P<X2>.+)|(?:find|compute|calculate|work out|give me|get|determine|take|use|grab|read off|read) (?P<X3>.+)", low)
    target = _groups(m)["X"] if m else low
    v = read(ws, target)
    if v is None and m:
        v = resolve(ws, target)
    hm = re.fullmatch(r"how (?:many|much) (?P<X>.+?)(?: (?:are|is) there| (?:are|is) (?:in|on) (?P<W>.+)| do you see| can you see| (?:does|do) (?P<S>.+?) (?:have|show|contain|hold))?", low)
    if v is None and hm:
        what = hm.group("X") + (" in " + hm.group("W") if hm.group("W") else "") + (" in " + hm.group("S") if hm.group("S") else "")
        v = resolve(ws, "the number of " + what, "number")
    if v is None and re.match(r"(?:what|which|where|who)\b", low):
        wk = "word" if re.match(r"(?:what|which) (?:colou?r|shape|name|word|animal|sport|thing|object|day|month|city|place|kind|type|team|person|one)\b|who\b|where\b", low) else None
        m2 = re.fullmatch(r"(?:which|what|who) (?:[\w-]+ )?(?:has|is|was|got|scored|equals|goes with|matches) (?:the (?:number|value) )?(.+)", low)
        if m2 and wk:                                # inverse lookup over stated facts: "which colour has the number said in the clip"
            x = resolve(ws, m2.group(1), "number")
            if x is not None:
                hits = [k for k, val in getattr(ws, "memory_facts", {}).items() if val == x]
                if len(hits) == 1:
                    v = hits[0]
        if v is None:
            v = ws.board.find(low, kind=wk)          # "which sport is this thing used for" -> a board entry
    if v is None:
        return None
    return v, True, None


# ---------------------------------------------------------------------------- directives
FORMAT = [
    (r"(?:please )?(?:answer|reply|respond|write (?:it|the answer|your answer)|give (?:it|the answer|your answer)|say it)"
     r"(?: back)?(?: to me)? (?:in (?:all )?(?:capital letters|capitals|caps|upper ?case))", "upper"),
    (r"(?:please )?(?:answer|reply|respond|give (?:the answer|your answer|it)|write (?:the answer|your answer|it))"
     r" (?:in words|as (?:a )?words?|spelled out|written out)", "words"),
    (r"(?:please )?(?:answer|reply|respond|give (?:the answer|your answer|it)|write (?:the answer|your answer|it)) (?:in (?:lower ?case|small letters))", "lower"),
]
ATTEND = re.compile(r"(?:(?:please )?(?:look at|listen to|check out|take a look at|have a look at|consider|see|study|examine|"
                    r"play|hear|view|open|use) (?:this|these|the|that|my|those)(?: \w+){0,3}|here (?:is|are) (?:a |an |the |some |my )?(?:\w+ ?){1,3}|"
                    r"(?:i have|i've got|i'm sending|i am sending|attached is|attached are) (?:a |an |the |some |this )?(?:\w+ ?){1,3})", re.I)


VAL = r"(\$?-?\d[\d,]*(?:\.\d+)?%?|'[^']+'|\"[^\"]+\"|[a-z]+)"


WH_WORD = re.compile(r"(?:what|which) (?:colou?r|shape|name|word|animal|sport|thing|object|day|month|city|place|kind|type|team|person|one)\b|who\b|where\b", re.I)


def _facts(s):
    """'Remember these: red is 3, green is 9, blue is 6' / 'Ana is 31, Bilal is 27 and Cora is 35' /
    'my lucky number is 5' / 'the code word is 'lantern'' -> [(subject, value text)]; None if not all items read."""
    body = re.sub(r"^(?:please )?(?:remember|memorise|memorize|note|keep in mind|keep (?:these|this) in mind|some facts(?: first)?|facts|"
                  r"memory test|for the record|fyi)(?: (?:these|this|that|the following))?(?: [\w\s]{0,20}?)?\s*:\s*", "", s)
    items = [x.strip() for x in re.split(r",\s*(?:and\s+)?|\s+and\s+(?=[\w\s']+? (?:is|are|=)\b)|;\s*", body) if x.strip()]
    out = []
    for it in items:
        m = re.fullmatch(r"(?:the |my |our |your )?([\w\s'-]{1,30}?)\s+(?:is|are|=|equals|was)\s+" + VAL + r"(?:\s+years old)?", it)
        m2 = re.fullmatch(r"(?:the )?([a-z][\w\s'-]{1,30}?)\s+" + VAL, it) if not m and body != s else None
        mm = m or m2
        if (not mm or len(mm.group(1).split()) > 4 or mm.group(1) in ("it", "that", "this", "today", "there")
                or re.match(r"(?:if|suppose|say|when|assume|given)\b", mm.group(1)) or mm.group(1).endswith("today")):
            return None
        out.append((("my " if re.match(r"my\b", it) else "") + mm.group(1).strip(), mm.group(2)))
    return out or None


LAYOUT = None


def _layout():
    from ws.board import words_of
    return words_of("each every line row rows column columns grid grids left right separated separate slash slashes dot dots "
                    "period periods empty blank cell cells means mean stands stand for turns turn into becomes become change "
                    "changes example examples pair pairs before after input output inputs outputs picture show shows "
                    "shown below above following these those here some same rule top bottom written as a an character characters "
                    "symbol symbols digit digits colour colours number numbers zero")


def directive(ws, raw):
    global LAYOUT
    if LAYOUT is None:
        LAYOUT = _layout()
    """A clause that only says how to answer, or only points at an input: ('format', name) / ('skip',)."""
    s = clean(raw).lower()
    for rx, name in FORMAT:
        if re.fullmatch(rx, s):
            return ("format", name)
    m = re.fullmatch(r"(?:let|set|put|define)\s+([a-z])\s+(?:be|=|equal|equal to|equals|stand for|be equal to)\s+(.+)"
                     r"|(?:if|suppose|say|assume)\s+([a-z])\s+(?:is|=|equals)\s+(.+)|([a-z])\s*=\s*(.+)", s)
    if m and (m.group(1) or m.group(3) or m.group(5)) not in ("a", "i") or (m and re.match(r"(?:let|set|define)\b", s)):
        var = m.group(1) or m.group(3) or m.group(5)
        return ("bind", var, m.group(2) or m.group(4) or m.group(6))
    from ws.settings import on as _on
    facts = _facts(s) if _on("facts") else None
    if facts:
        return ("facts", facts)
    m = re.fullmatch(r"(?:and )?(?:call|name|label) (?:that|it|this|the result|the answer|that number|the total|that total) ([a-z])", s)
    if m:
        return ("bind", m.group(1), None)
    m = re.fullmatch(r"(?:if |suppose |say |given that |assume )?(?:today is|it is|it's) (monday|tuesday|wednesday|thursday|friday|saturday|sunday)(?: today)?", s)
    if m:
        return ("fact", "today", m.group(1))
    m = re.fullmatch(r"(?:start|begin) (?:from|with|at) (.+)|(?:let's |let us )?(?:take|use|consider|pick) (?:the (?:number|date|word|value) )(.+)"
                     r"|(?:now |first )?(?:look at|focus on|take|read|find|check) (the (?:top|bottom|first|second|third|last|middle|left|right)[\w\s-]*"
                     r"(?:row|column|cell|corner)[\w\s-]*)", s)
    if m:
        return ("value", m.group(1) or m.group(2) or m.group(3))
    if ws.inputs.get("grid_demos") is not None and not re.search(r"\?|\b(?:how|what|which|count|add|multiply|is|are|tell|give)\b", s):
        from ws.board import words_of
        if words_of(s) <= LAYOUT:
            return ("skip",)                        # "In these grids a dot means an empty cell."
    if re.fullmatch(r"(?:answer|reply|write (?:it|the answer)) (?:like|as|in the form|in the format) .+|rule(?: \w)?|here (?:are|is) (?:some |a few )?(?:grid )?examples?", s):
        return ("skip",)
    if ATTEND.fullmatch(s) and not re.search(r"\b(?:how|what|which|add|multiply|count|tell|is|are)\b", s.split(" ", 1)[-1]):
        return ("skip",)
    return None
