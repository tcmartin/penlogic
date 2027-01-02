"""One reader for tasks given by values in a chat message (CORE.md 2.2).

`read(text)` finds, anywhere in the message and whatever the layout:
  - grid demonstrations and a test grid ("Example 1 input:" blocks, digit rows with or without spaces,
    [[..]] -> [[..]] pairs, Input/Output/Before/After labels);
  - example pairs and a query (x -> y, x => y, f(x) = y, "x gives y", "x becomes y", "put in x, get y",
    "x -> ?", "what is f(x)?", "what does x give?", "what about x?");
  - a sequence to continue ("next number in 2, 4, 8", "1, 3, 6, 10, ?");
  - a Python snippet whose output is asked for ("what does this print?").
It returns a Task, or None. The words left over after the values are removed are kept in `task.rest`; `task.safe`
is False when they could change the task (numbers, or operation words such as "double" or "then"), so that
requests which combine a learned mapping with more work go to the workspace instead.
"""
import ast
import re
from dataclasses import dataclass, field

from .values import is_grid


@dataclass
class Task:
    kind: str                       # "examples" | "grid" | "sequence" | "print"
    examples: list = field(default_factory=list)   # [(input, output)]
    query: object = None
    code: str = ""
    rest: str = ""
    safe: bool = True
    form: str = ""                  # which reader found it (for the episode log)


# ---------------------------------------------------------------------------- literals
def literals(text):
    """Top-level bracketed literals: [(start, end, value)], parsed with ast.literal_eval."""
    out, i, n = [], 0, len(text)
    while i < n:
        if text[i] == "[":
            depth, j = 0, i
            while j < n:
                if text[j] == "[":
                    depth += 1
                elif text[j] == "]":
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            if j < n:
                try:
                    v = ast.literal_eval(text[i:j + 1])
                    out.append((i, j + 1, v))
                    i = j + 1
                    continue
                except (ValueError, SyntaxError, MemoryError, RecursionError):
                    pass
        i += 1
    return out


STOP = set("""a an the it is are was be this that these those what which who how why when where and or but so then if
of to in on at by for from with as into onto i me my you your we our they them he she his her its do does did can could
would should will get gets got give gives given make makes made turn turns become becomes map maps go goes same rule
example examples input output test next number numbers term pattern sequence answer value result please thanks ok
okay hey hi hmm well also now here there one two three""".split())

ARTICLE = set("the a an it this that us me you them".split())
NUM = r"-?\d+(?:\.\d+)?"
QSTR = r"'[^'\n]{1,40}'|\"[^\"\n]{1,40}\""
WORD = r"[A-Za-z][A-Za-z'\-]{0,30}"
ARROW = (r"\s*(?:->|→|=>|⟶|⇒|\bmaps? (?:on)?to\b|\bbecomes?\b|\bgives?\b|\bturns? into\b|\bgoes to\b|\bproduces?\b|"
         r"\byields?\b|\breturns?\b|\bis sent to\b|\bchanges? (?:in)?to\b)\s*")


def _val(s):
    s = s.strip()
    if re.fullmatch(NUM, s):
        return float(s) if "." in s else int(s)
    if re.fullmatch(QSTR, s):
        return s[1:-1]
    if re.fullmatch(WORD, s):
        return s
    return None


def _mask(text, spans, ch="\x00"):
    t = list(text)
    for s, e in spans:
        for k in range(s, e):
            t[k] = ch
    return "".join(t)


# ---------------------------------------------------------------------------- grids
LABEL = re.compile(r"^\s*(?:(?:example|pair|demo|case|train(?:ing)?)\s*#?\s*(\d+)\s*[:,.\-]?\s*)?"
                   r"(input|output|in|out|before|after|question|query|test(?:\s+(?:input|grid|case|question))?)"
                   r"(?:\s+grid)?\s*(?:#?\d+)?\s*[:=\-]?\s*(.*)$", re.I)
ROW = re.compile(r"^\s*\[?\s*\d(?:\s*[, ]\s*\d)*\s*\]?\s*,?\s*$")
ROWC = re.compile(r"^\s*\d{1,30}\s*$")


def _row(line, compact):
    if compact and ROWC.match(line) or ROW.match(line) and (re.search(r"[ ,]", line.strip(" []")) or compact):
        return [int(x) for x in re.findall(r"\d", line)]
    return None


def read_grid_blocks(text):
    """Labelled blocks: 'Example 1 input:' (or Input/Output/Before/After/Test) then rows of digits."""
    lines = text.split("\n")
    blocks, used = [], []
    i = 0
    while i < len(lines):
        m = LABEL.match(lines[i])
        if m and not re.search(r"[a-z]{3,}", m.group(3) or "", re.I):
            role = m.group(2).lower()
            role = ("in" if role in ("input", "in", "before") else "out" if role in ("output", "out", "after")
                    else "test")
            rows, j = [], i + 1
            inline = (m.group(3) or "").strip()
            if inline.startswith("[["):
                lit = literals(inline)
                if lit and is_grid(lit[0][2]):
                    blocks.append((role, [list(r) for r in lit[0][2]]))
                    used.append(i)
                    i += 1
                    continue
            compact = None
            while j < len(lines):
                ln = lines[j].rstrip(" .")
                if not ln.strip():
                    if rows:
                        break
                    j += 1
                    continue
                if compact is None:
                    compact = bool(ROWC.match(ln)) and not re.search(r"[ ,]", ln.strip())
                r = _row(ln, compact)
                if r is None:
                    break
                rows.append(r)
                j += 1
            if rows and len({len(r) for r in rows}) == 1:
                blocks.append((role, rows))
                used.extend(range(i, j))
                i = j
                continue
        i += 1
    if not blocks:
        return None
    demos, test, pending = [], None, None
    for role, g in blocks:
        if role == "in":
            if pending is not None:
                test = pending
            pending = g
        elif role == "out" and pending is not None:
            demos.append((pending, g))
            pending = None
        elif role == "test":
            test = g
            pending = None
    if pending is not None:
        test = pending
    if len(demos) < 1 or test is None:
        return None
    rest = "\n".join(l for k, l in enumerate(lines) if k not in set(used))
    return demos, test, rest


def read_grid_literals(text):
    """[[..]] -> [[..]] pairs (or 'input [[..]] output [[..]]'), then a last [[..]] as the test grid."""
    lits = [(s, e, v) for s, e, v in literals(text) if is_grid(v)]
    if len(lits) < 3:
        return None
    demos, used, k = [], [], 0
    while k + 1 < len(lits):
        s1, e1, a = lits[k]
        s2, e2, b = lits[k + 1]
        between = text[e1:s2]
        if re.fullmatch(r"\s*(?:,?\s*(?:->|→|=>|⇒|becomes|gives|turns into|maps to|goes to|output(?:\s*:)?|to)\s*)\s*:?\s*", between, re.I):
            demos.append(([list(r) for r in a], [list(r) for r in b]))
            used += [(s1, e1), (s2, e2)]
            k += 2
        else:
            k += 1
    if not demos:
        return None
    rest_lits = [(s, e, v) for s, e, v in lits if (s, e) not in used and s > used[-1][1]]
    if not rest_lits:
        return None
    s, e, q = rest_lits[-1]
    used.append((s, e))
    return demos, [list(r) for r in q], _mask(text, used, " ")


# ---------------------------------------------------------------------------- examples
def _vals(text):
    """Candidate value tokens with spans: bracket literals first, then numbers, quoted strings and words."""
    toks = [(s, e, v) for s, e, v in literals(text) if not is_grid(v) or len(v) < 2]
    masked = _mask(text, [(s, e) for s, e, _ in toks])
    for m in re.finditer(rf"(?<![\w.]){NUM}(?![\w.]\w)|{QSTR}|(?<![\w'-]){WORD}", masked):
        v = _val(m.group(0))
        if v is not None:
            toks.append((m.start(), m.end(), v))
    return sorted(toks, key=lambda t: t[0])


def _kindkey(v):
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, (int, float)):
        return "num"
    if isinstance(v, str):
        return "str"
    if isinstance(v, (list, tuple)):
        return "list"
    return "?"


def read_pairs(text):
    """Arrow-style pairs: VAL ARROW VAL (query when the right side is '?' or 'what')."""
    toks = _vals(text)
    pairs, query, used = [], None, []
    for i, (s, e, a) in enumerate(toks):
        m = re.match(ARROW + r"(\?|what\b|\bwhat\?)?", text[e:], re.I)
        if not m or m.end() == 0 or not m.group(0).strip():
            continue
        if m.group(1):
            if query is None:
                query = (s, a)
                used.append((s, e + m.end()))
            continue
        nxt = [t for t in toks[i + 1:] if t[0] == e + m.end()]
        if not nxt:
            continue
        b = nxt[0]
        symbolic = bool(re.match(r"\s*(?:->|→|=>|⟶|⇒)", text[e:]))
        if not symbolic and (isinstance(a, str) and a.lower() in STOP or isinstance(b[2], str) and b[2].lower() in ARTICLE):
            continue
        pairs.append((s, b[1], a, b[2]))
        used.append((s, b[1]))
    return pairs, query, used


FN = re.compile(r"\b([A-Za-z]\w{0,12})\s*\(\s*([^()]{1,200}?)\s*\)\s*(?:(?:should|will|would|must)\s+)?"
                r"(?:==|=|is|equals|returns?|gives?|outputs?|becomes?|->|→|be)\s*")


def read_calls(text):
    """f(x) = y style examples (several arguments allowed); 'f(x) = ?' or 'what is f(x)' as the query."""
    pairs, query, used, name = [], None, [], None
    for m in FN.finditer(text):
        args = _args(m.group(2))
        if args is None:
            continue
        if name is None:
            name = m.group(1)
        elif m.group(1) != name:
            continue
        rhs = text[m.end():]
        if re.match(r"\s*\?|\s*what\b", rhs, re.I):
            query = (m.start(), args)
            used.append((m.start(), m.end() + len(re.match(r"\s*\?|\s*what\b", rhs, re.I).group(0))))
            continue
        lit = literals(rhs[:400])
        if lit and lit[0][0] == len(rhs) - len(rhs.lstrip()):
            v, end = lit[0][2], m.end() + lit[0][1]
        else:
            mv = re.match(rf"\s*({NUM}(?![\w.]\w)|{QSTR}|True|False|None|{WORD})", rhs)
            if not mv:
                continue
            tok = mv.group(1)
            v = {"True": True, "False": False, "None": None}[tok] if tok in ("True", "False", "None") else _val(tok)
            if isinstance(v, str) and v.lower() in STOP:
                continue
            end = m.end() + mv.end()
        pairs.append((m.start(), end, args, v))
        used.append((m.start(), end))
    if query is None and name:
        q = re.search(rf"\b(?:what(?:'s| is| would be| will be| does)|find|compute|give me|and)\s+{re.escape(name)}\s*\(\s*([^()]{{1,200}}?)\s*\)", text, re.I)
        if q:
            args = _args(q.group(1))
            if args is not None:
                query = (q.start(), args)
                used.append(q.span())
    return pairs, query, used


def _args(s):
    try:
        v = ast.literal_eval("(" + s + ",)")
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        if re.fullmatch(WORD, s.strip()):
            return (s.strip(),)
        return None
    return v


PUTIN = re.compile(rf"(?:put in|input|enter|feed(?: it)?|give it|start with|plug in|for)\s+({NUM}|{QSTR}|\[[^\]]*\])\s*,?\s*"
                   rf"(?:(?:I|you|we) (?:get|got|receive)|out comes|it (?:gives|returns|outputs|says)|(?:the )?output is|the answer is)\s+"
                   rf"({NUM}|{QSTR}|\[[^\]]*\])", re.I)


QUERY = [
    rf"what (?:do|would|will|does) (?:I|you|we|it) get (?:for|from|with|if (?:I|you) put in)\s+(?P<v>{NUM}|{QSTR}|\[[^\]]*\]|{WORD})",
    rf"what (?:does|do|would|will|should) (?P<v>{NUM}|{QSTR}|\[[^\]]*\]|{WORD}) (?:become|give|map to|turn into|produce|return|go to|be)",
    rf"what (?:about|is|would be|'s)\s+(?P<v>{NUM}|{QSTR}|\[[^\]]*\]|{WORD})\s*(?:\?|$)",
    rf"(?:and|so|then|now)\s+(?P<v>{NUM}|{QSTR}|\[[^\]]*\]|{WORD})\s*\?",
    rf"(?:apply (?:it|the rule|that|this) to|do the same (?:for|to|with)|try|predict)\s+(?P<v>{NUM}|{QSTR}|\[[^\]]*\]|{WORD})",
]


def _query_after(text, after):
    best = None
    for p in QUERY:
        for m in re.finditer(p, text, re.I):
            if m.start() < after:
                continue
            tok = m.group("v")
            v = _lit(tok)
            if v is None or isinstance(v, str) and v.lower() in STOP:
                continue
            if best is None or m.start() < best[0]:
                best = (m.start(), v, m.span())
    return best


def read_examples(text):
    pairs, query, used = read_calls(text)
    form = "call"
    if len(pairs) < 2:
        pairs, query, used = read_pairs(text)
        form = "arrow"
        pairs = [(s, e, a, b) for s, e, a, b in pairs]
    ps = [(m.start(), m.end(), _lit(m.group(1)), _lit(m.group(2))) for m in PUTIN.finditer(text)]
    if ps and form == "arrow":   # "When I put in 2 I get 10, 3 gives 15, and 4 gives 20"
        pairs = sorted(ps + [p for p in pairs if not any(p[0] < e and s < p[1] for s, e, _, _ in ps)])
        used = used + [(s, e) for s, e, _, _ in ps]
        form = "putin"
    if len(pairs) < 2:
        return None
    if form == "call":
        exs = [(a[0] if len(a) == 1 else list(a), b) for _, _, a, b in pairs]
    else:
        exs = [(a, b) for _, _, a, b in pairs]
    ins = {_kindkey(a) for a, _ in exs}
    outs = {_kindkey(b) for _, b in exs}
    if len(ins) > 1 or len(outs) > 1:
        return None
    last = max(e for _, e, _, _ in pairs)
    if query is None:
        q = _query_after(text, last)
        if q:
            query = (q[0], q[1])
            used.append(q[2])
    if query is None:
        return None
    qv = query[1]
    if form == "call" and isinstance(qv, tuple):
        qv = qv[0] if len(qv) == 1 else list(qv)
    if _kindkey(qv) not in ins:
        return None
    return Task("examples", [(_plain(a), _plain(b)) for a, b in exs], _plain(qv), rest=_mask(text, used, " "), form=form)


def _lit(s):
    s = s.strip()
    if s.startswith("["):
        try:
            return ast.literal_eval(s)
        except (ValueError, SyntaxError):
            return None
    return _val(s)


def _plain(v):
    if isinstance(v, tuple):
        return [_plain(x) for x in v]
    if isinstance(v, list):
        return [_plain(x) for x in v]
    return v


# ---------------------------------------------------------------------------- sequences
SEQ = rf"{NUM}(?:\s*,\s*{NUM}){{2,}}"


def read_sequence(text):
    pats = [rf"(?:next|following|missing)\s+(?:number|term|one|value|element)s?\b[^0-9\-]{{0,40}}?(?P<s>{SEQ})",
            rf"(?:what comes next|what's next|continue|extend|complete)\b[^0-9\-]{{0,30}}?(?P<s>{SEQ})",
            rf"(?P<s>{SEQ})\s*,\s*(?:\?|_+|\.\.\.\s*\?|what)",
            rf"(?P<s>{SEQ})\s*(?:,|\.\.\.|…)?\s*[-–—:]?\s*(?:what|which)\s+(?:number\s+)?(?:comes|is)\s+next"]
    for p in pats:
        m = re.search(p, text, re.I)
        if m:
            seq = [float(x) if "." in x else int(x) for x in re.findall(NUM, m.group("s"))]
            return Task("sequence", query=seq, rest=_mask(text, [m.span("s")], " "), form="sequence")
    return None


# ---------------------------------------------------------------------------- code output
ASKPRINT = re.compile(r"\bwhat (?:would|does|will|is|gets?|do(?:es)?)\b[^.?\n]{0,40}\b(?:print|output|display|show)|"
                      r"\b(?:output|result) of (?:this|the following|that) (?:code|snippet|program|python)", re.I)


def read_print(text):
    if not ASKPRINT.search(text):
        return None
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    if m:
        code = m.group(1)
    else:
        lines = text.split("\n")
        start = next((k for k, l in enumerate(lines) if re.match(r"\s*(?:print\(|for |while |if |def |import |[A-Za-z_]\w*\s*(?:=|\+=|-=|\*=)|[A-Za-z_]\w*\.\w+\()", l)), None)
        if start is None:
            return None
        code = "\n".join(lines[start:])
    if "print" not in code:
        return None
    return Task("print", code=code.strip("\n"), rest=text.replace(code, " "), form="print")


# ---------------------------------------------------------------------------- write a function
WRITE = re.compile(r"\b(?:write|implement|code(?: up)?|create|make|give me|need|want|define|build)\b[^.?!\n]{0,80}?"
                   r"\b(?:function|program|method|def|procedure|routine|one-liner)\b", re.I)
LINE = re.compile(r"^\s*(?:[-*•]\s*)?(.+?)\s*(?:=>|->|→|⇒|gives|returns|==)\s*(.+?)\s*$")


def read_function(text):
    """'Write a function f that ... f(x) should return y' and 'input => output' example lines: a program to write."""
    if not WRITE.search(text):
        return None
    pairs, _, _ = read_calls(text)
    exs = [(list(a), b) for _, _, a, b in pairs]
    name = None
    m = re.search(r"\bfunction\s+(?:called\s+|named\s+)?`?([A-Za-z_]\w*)`?\s*(?:\(|that|which|to|,|:|\s)", text)
    if m and m.group(1).lower() not in ("that", "which", "to", "in", "for", "called", "named", "the", "a", "python", "f"):
        name = m.group(1)
    if pairs:
        cm = FN.search(text)
        name = cm.group(1) if cm else name
    if len(exs) < 2:
        exs = []
        for ln in text.split("\n"):
            lm = LINE.match(ln)
            if not lm:
                continue
            args, out = _args(lm.group(1)), _lit2(lm.group(2))
            if args is None or out is _BAD:
                continue
            exs.append((list(args), out))
    if len(exs) < 2 or len({len(a) for a, _ in exs}) != 1:
        return None
    # the specification starts at the sentence that asks for the function; chatter before it only confuses retrieval
    w = WRITE.search(text)
    start = max(text.rfind(p, 0, w.start()) for p in (". ", "! ", "? ", "\n", ": ", " - "))
    spec = text[start + 2:] if start >= 0 else text
    return Task("function", [(_plain(a), _plain(b)) for a, b in exs], None, rest=spec.strip(), code=name or "f", form="function")


_BAD = object()


def _lit2(s):
    try:
        return ast.literal_eval(s.strip().rstrip(".,;"))
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return _BAD


# ---------------------------------------------------------------------------- the reader
MODIFY = re.compile(r"\b(?:double|doubled|twice|triple|half|halve|add|added|plus|minus|subtract|times|multipl\w*|divid\w*|"
                    r"squared?|cubed?|sum|total|reverse\w*|backwards|sort\w*|count\w*|how many|letters?|vowels?|then|"
                    r"after that|afterwards|upper ?case|capitals?|spell\w*|in words|more than|less than|fewer|bigger|"
                    r"smaller|larger|difference|product|remainder|modulo|percent|average|mean)\b", re.I)


def words_of(rest):
    """The request's own words once its values are taken out (a description for the learner's synthesiser)."""
    return re.sub(r"(?:(?<=^)|(?<=\s))[,.;:?!-]+(?=\s|$)", " ", " ".join(rest.split())).strip()[:300]


def _safe(rest):
    r = re.sub(r"\b(?:example|pair|demo|case)\s*#?\s*\d+\b", " ", rest, flags=re.I)
    r = re.sub(r"\bf\(\s*\)|\s+", " ", r)
    return not re.search(r"\d", r) and not MODIFY.search(r)


def read(text):
    """The task the message gives by values, or None (see the module docstring). Never raises."""
    if not isinstance(text, str) or len(text) > 20000:
        return None
    try:
        return _read(text)
    except (ValueError, SyntaxError, TypeError, IndexError, KeyError, RecursionError, MemoryError):
        return None


def _read(text):
    t = read_print(text)
    if t:
        t.safe = True
        return t
    t = read_function(text)
    if t:
        t.safe = True          # the words around the examples are the specification here
        return t
    g = read_grid_blocks(text) or read_grid_literals(text)
    if g:
        demos, test, rest = g
        return Task("grid", demos, test, rest=rest, safe=_safe(rest), form="grid")
    t = read_examples(text)
    if t:
        t.safe = _safe(t.rest)
        return t
    t = read_sequence(text)
    if t:
        t.safe = _safe(t.rest)
        return t
    t = read_equation(text)
    if t:
        t.safe = _safe(t.rest)
        return t
    return None


# ---------------------------------------------------------------------------- equations
EQTOK = r"(?:\d+(?:\.\d+)?|(?<![A-Za-z])[a-z](?![A-Za-z])|[-+*/^()×÷. ])+"
EQ = re.compile(r"(?:\bsolve\b(?:\s+for\s+([a-z])\b)?|\bfind\s+([a-z])\b|\bwhat\s+is\s+([a-z])\b|\bvalue\s+of\s+([a-z])\b)"
                r"[^=\n]{0,40}?(" + EQTOK + "=" + EQTOK + r")\s*(?:[?.!,]|$)", re.I | re.M)


def read_equation(text):
    """'Solve 2(x + 1) = 22', 'find x if 3x - 4 = 11', 'what is y when 5y = 35?': one equation, one unknown letter."""
    m = EQ.search(text)
    if not m:
        return None
    eq = m.group(5).strip()
    letters = set(re.findall(r"(?<![A-Za-z])([a-z])(?![A-Za-z])", eq))
    var = next((g for g in m.groups()[:4] if g), None) or (letters.pop() if len(letters) == 1 else None)
    if not var or re.search(r"[A-Za-z]{2,}", eq) or letters - {var}:
        return None
    return Task("equation", query=eq, code=var, rest=text.replace(m.group(0), " "), form="equation")
