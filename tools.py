"""Choose functions and fill their arguments from a user request. No model is called.

predict(messages, functions) -> list of {"name": str, "arguments": dict}
An empty list means the request should be answered in text.
"""

import json, math, re
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).parent
STOP = set("""a an the of to in on for with and or by at from is are was be been being it its this that these
those my me i you your we our us he she they them his her their what which who whom how when where why do does did
can could would should will shall may might must please find get give tell show calculate compute determine let
also then using use about into as than so if any some all each per vs versus value number what's it's who's how's that's there's i'm let's i'd i'll""".split())
NUMWORD = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}
NUMWORD.update(twenty=20, thirty=30, forty=40, fifty=50, hundred=100, thousand=1000, dozen=12, half=0.5, rest=0)


def stem(w):
    w = w.lower()
    for suf in ("ations", "ation", "ings", "ing", "ies", "ied", "ers", "er", "es", "ed", "ly", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[: -len(suf)] + ("y" if suf in ("ies", "ied") else "")
    return w


def words(s):
    return [m.group(0) for m in re.finditer(r"[A-Za-z][A-Za-z']*", s)]


ABBR = dict(std="standard", dev="deviation", temp="temperature", num="number", qty="quantity", amt="amount",
            desc="description", min="minimum", max="maximum", avg="average", info="information", loc="location",
            lat="latitude", lon="longitude", lng="longitude", init="initial", dist="distance", calc="calculate",
            pct="percent", perc="percentage", freq="frequency", vel="velocity", acc="acceleration", src="source",
            dest="destination", dept="department", addr="address", tel="telephone", qty_="quantity", img="image",
            msg="message", doc="document", db="database", config="configuration", param="parameter", ref="reference",
            usr="user", pwd="password", dob="birth", yr="year", mo="month", hr="hour", sec="second", ms="millisecond")


def split_name(name):
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
    out = []
    for w in re.split(r"[^A-Za-z]+", s):
        if w:
            w = w.lower()
            out.append(w)
            if w in ABBR:
                out.append(ABBR[w])
    return out


@lru_cache(None)
def neighbors():
    p = HERE / "weights-neighbors.json"
    if not p.exists():
        return {}
    raw = json.loads(p.read_text())
    return {w: {v: s for v, s in ns[:10]} for w, ns in raw.items()}


def related(a, b):
    """1 for the same stem, a fraction for words the three models place close together."""
    if a == b or stem(a) == stem(b):
        return 1.0
    nb = neighbors()
    s = max(nb.get(a, {}).get(b, 0), nb.get(b, {}).get(a, 0))
    return min(0.6, s * 1.5) if s else 0.0


# ---------------------------------------------------------------- candidates

NUM = r"(?<![\w.^*])-?\$?(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?%?"


class Span:
    def __init__(self, kind, value, start, end, text):
        self.kind, self.value, self.start, self.end, self.text = kind, value, start, end, text

    def __repr__(self):
        return f"{self.kind}:{self.value!r}@{self.start}"


def numbers(q):
    out = []
    for m in re.finditer(NUM, q):
        t = m.group(0).replace("$", "").replace(",", "")
        pct = t.endswith("%")
        t = t.rstrip("%")
        try:
            v = float(t)
        except ValueError:
            continue
        if pct:
            out.append(Span("percent", v, m.start(), m.end(), m.group(0)))
            v = v / 100 if v > 1 else v
        end = m.end()
        sc = re.match(r"\s*(thousand|million|billion|trillion)\b", q[end:], re.I)
        if sc:
            v *= {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}[sc.group(1).lower()]
            end += sc.end()
            t = str(int(v)) if v == int(v) else str(v)
        out.append(Span("number", int(v) if v == int(v) and "." not in t and "e" not in t.lower() else v, m.start(), end, q[m.start():end]))
    has_digits = bool(re.search(r"\d", q))
    for m in re.finditer(r"\b(" + "|".join(NUMWORD) + r")\b", q, re.I):
        w = m.group(1).lower()
        if w in ("half", "rest") or (w == "one" and re.match(r"\s+(of|another|day|time)\b", q[m.end():])):
            continue
        out.append(Span("numword", NUMWORD[w], m.start(), m.end(), m.group(0)))
    return sorted(out, key=lambda s: s.start)


def quoted(q):
    out = []
    for m in re.finditer(r"[\"'`“‘]([^\"'`”’]{1,200})[\"'`”’]", q):
        if m.group(0)[0] == "'" and re.match(r"[a-z]", q[m.end():m.end() + 1] or " "):
            continue
        if len(m.group(1)) > 0.6 * len(q):
            continue
        out.append(Span("quoted", m.group(1), m.start(), m.end(), m.group(0)))
    return out


def names(q):
    """Capitalised spans such as 'New York City', 'Washington D.C.', 'Paris, France'."""
    out = []
    pat = r"(?:[A-Z][\w'.&-]*|of|the|de|la|and)(?:\s+(?:[A-Z][\w'.&-]*|of|the|de|la|del))*"
    for m in re.finditer(r"\b[A-Z][\w'.&-]*(?:\s+(?:of|the|de|la|del|von|van|[A-Z][\w'.&-]*))*", q):
        s = m.group(0).rstrip(".,")
        while s.split()[-1] in ("of", "the", "de", "la", "del", "von", "van"):
            s = " ".join(s.split()[:-1])
        if m.start() == 0 or re.search(r"[.?!]\s*$", q[: m.start()]):
            first = s.split()[0]
            if first.lower() in STOP or first.lower() in ("calculate", "find", "get", "what", "how", "retrieve", "fetch", "give", "list", "book", "search", "create", "show", "check", "convert", "provide", "predict", "compute", "identify", "who", "which", "when", "where", "i", "can", "could", "please", "tell"):
                rest = s.split()[1:]
                if not rest or not rest[0][0].isupper():
                    continue
                s = " ".join(rest)
                start = q.index(s, m.start())
            else:
                start = m.start()
        else:
            start = m.start()
        if s.lower() in STOP or len(s) < 2:
            continue
        end = start + len(s)
        m2 = re.match(r",\s*([A-Z]\.[A-Z]\.|[A-Z]{2}\b|[A-Z][a-z]+(?:\s[A-Z][a-z]+)?)(?=[\s,.?!]|$)", q[end:])
        if m2 and not re.match(r",\s*(and|or)\b", q[end:]):
            out.append(Span("name", s + ", " + m2.group(1), start, end + m2.end(), q[start:end + m2.end()]))
        out.append(Span("name", s, start, end, s))
    return out


MONTHS = {m: i + 1 for i, m in enumerate("january february march april may june july august september october november december".split())}
MONTHS.update({m[:3]: i for m, i in list(MONTHS.items())})
MONTHS["sept"] = 9


def dates(q):
    out = []
    mon = r"(?P<mon>" + "|".join(sorted(MONTHS, key=len, reverse=True)) + r")\.?"
    day = r"(?P<day>\d{1,2})(?:st|nd|rd|th)?"
    year = r"(?P<year>\d{4})"
    pats = [mon + r"\s*" + day + r"(?:,?\s*|,)" + year, day + r"\s+(?:of\s+)?" + mon + r",?\s*" + year,
            year + r"\s+" + mon + r"\s+" + day, r"(?P<year2>\d{4})[-/](?P<m2>\d{1,2})[-/](?P<d2>\d{1,2})",
            r"(?P<m3>\d{1,2})[-/](?P<d3>\d{1,2})[-/](?P<y3>\d{4})", mon + r"\s+" + day + r"(?![\d,])"]
    seen = []
    for k, pat in enumerate(pats):
        for m in re.finditer(pat, q, re.I):
            if any(m.start() < b and m.end() > a for a, b in seen):
                continue
            g = m.groupdict()
            try:
                if g.get("year2"):
                    y, mo, d = int(g["year2"]), int(g["m2"]), int(g["d2"])
                elif g.get("y3"):
                    y, mo, d = int(g["y3"]), int(g["m3"]), int(g["d3"])
                else:
                    y = int(g["year"]) if g.get("year") else None
                    mo, d = MONTHS[g["mon"].lower().rstrip(".")], int(g["day"])
            except (KeyError, TypeError, ValueError):
                continue
            if y is None:
                yy = re.findall(r"\b(19\d\d|20\d\d)\b", q)
                y = int(yy[0]) if yy else None
            seen.append((m.start(), m.end()))
            out.append(Span("date", (y, mo, d), m.start(), m.end(), m.group(0)))
    return out


def format_date(v, spec):
    y, mo, d = v
    desc = spec.get("description", "") or ""
    f = re.search(r"(YYYY|yyyy)[-/.](MM|mm)[-/.](DD|dd)|(MM|mm)[-/.](DD|dd)[-/.](YYYY|yyyy)|(DD|dd)[-/.](MM|mm)[-/.](YYYY|yyyy)|(MM|mm)[-/.](DD|dd)", desc)
    sep = "-"
    if f:
        sep = re.search(r"[-/.]", f.group(0)).group(0)
        t = f.group(0).upper()
        parts = re.split(r"[-/.]", t)
        vals = {"YYYY": f"{y:04d}" if y else "", "MM": f"{mo:02d}", "DD": f"{d:02d}"}
        return sep.join(vals[p] for p in parts)
    return f"{y:04d}-{mo:02d}-{d:02d}" if y else f"{mo:02d}-{d:02d}"


def literals(q):
    import ast
    out = []
    for m in re.finditer(r"\[[^\[\]]*(?:\[[^\[\]]*\][^\[\]]*)*\]|\{[^{}]*\}|\((?:\s*-?[\d.]+\s*[NSEW]?\s*,)+\s*-?[\d.]+\s*[NSEW]?\s*\)", q):
        t = m.group(0)
        if t.startswith("("):
            vals = []
            for x in re.findall(r"(-?[\d.]+)\s*([NSEW]?)", t):
                v = float(x[0]) * (-1 if x[1] in "SW" and x[1] else 1)
                vals.append(v)
            out.append(Span("literal", vals, m.start(), m.end(), t))
            continue
        try:
            v = ast.literal_eval(t)
        except Exception:
            try:
                v = json.loads(t)
            except Exception:
                continue
        out.append(Span("literal", list(v) if isinstance(v, tuple) else v, m.start(), m.end(), t))
    m = re.search(r"((?:'\w+'\s*:\s*'[^']*'\s*,?\s*){2,})", q)
    if m:
        import ast
        try:
            out.append(Span("literal", ast.literal_eval("{" + m.group(1).rstrip(", ") + "}"), m.start(), m.end(), m.group(1)))
        except Exception:
            pass
    return out


def expressions(q):
    out = []
    for m in re.finditer(r"\b(?:[a-z]\(x\)\s*=\s*)?(?:[a-z]{2,6}\([^()]*(?:\([^()]*\))?[^()]*\)(?:\s*[-+*/^]\s*[\w.]+)*)", q):
        t = re.sub(r"^[a-z]\(x\)\s*=\s*", "", m.group(0)).replace("^", "**")
        if re.match(r"(?:exp|sin|cos|tan|log|ln|sqrt|abs|e)\(", t):
            out.append(Span("expr", t, m.start(), m.end(), m.group(0)))
    for m in re.finditer(r"(?:[a-z]\s*=\s*)?(?:[-\d.]*[a-z](?:\^\d+|\*\*\d+)?|\d+)(?:\s*[-+*/^]\s*(?:[\d.]*[a-z]?(?:\^\d+|\*\*\d+)?|\d+))+", q):
        t = m.group(0).strip().rstrip(".,")
        if not re.search(r"[a-z]", t) or not re.search(r"[\^*+/-]", t) or re.fullmatch(r"[a-z]+-[a-z]+", t):
            continue
        t = re.sub(r"^(?:[a-z]\(x\)|y)\s*=\s*", "", t)
        if any(o.start <= m.start() < o.end for o in out):
            continue
        out.append(Span("expr", t.replace("^", "**"), m.start(), m.end(), t))
    return out


def phrases(q):
    """Noun phrases after cue words: 'in the plasma membrane', 'about cats'."""
    out = []
    for m in re.finditer(r"\b(?:for|of|about|in|on|at|from|to|with|named|called|titled|by|near|regarding|like|between|under|into)\b", q, re.I):
        rest = q[m.end():]
        ws = re.findall(r"[A-Za-z][\w'-]*|[^\sA-Za-z]", rest)[:7]
        keep = []
        for w in ws:
            if not re.match(r"[A-Za-z]", w):
                break
            if w.lower() in ("a", "an", "the", "my", "our", "your", "their", "his", "her") and not keep:
                continue
            if w.lower() in STOP:
                break
            keep.append(w)
            if len(keep) == 5:
                break
        if keep:
            st = q.index(keep[0], m.end())
            for k in range(1, len(keep) + 1):
                t = q[st:q.index(keep[k - 1], st) + len(keep[k - 1])]
                out.append(Span("phrase", t, st, st + len(t), t))
    return out


def content_words(q):
    return [Span("word", m.group(0).lower() if not m.group(0)[0].isupper() or m.start() == 0 else m.group(0), m.start(), m.end(), m.group(0))
            for m in re.finditer(r"[A-Za-z][\w'-]+", q) if m.group(0).lower() not in STOP and len(m.group(0)) > 2]


@lru_cache(None)
def slots():
    p = HERE / "slots.json"
    return {k: set(v) for k, v in json.loads(p.read_text()).items()} if p.exists() else {}


def value_fit(pname, value):
    """Has a word like this filled a parameter with this name before? Neighbours generalise."""
    if not isinstance(value, str):
        return 0.0
    seen = set().union(*[slots().get(t, set()) for t in split_name(pname)] or [set()])
    if not seen:
        return 0.0
    vw = [w for w in re.findall(r"[a-z]+", value.lower()) if w not in STOP]
    if not vw:
        return 0.0
    best = 0.0
    for w in vw:
        if w in seen:
            best = max(best, 1.0)
        else:
            best = max(best, max((related(w, x) for x in seen), default=0.0))
    return best


def lists(q, items):
    """Group spans joined by commas/and into lists."""
    out = []
    items = sorted(items, key=lambda s: s.start)
    i = 0
    while i < len(items):
        group = [items[i]]
        j = i + 1
        while j < len(items) and re.fullmatch(r"\s*(?:,|,?\s*and|,?\s*or|&)\s*(?:the\s+)?", q[group[-1].end:items[j].start]):
            group.append(items[j])
            j += 1
        if len(group) > 1:
            out.append(Span("list", [g.value for g in group], group[0].start, group[-1].end, q[group[0].start:group[-1].end]))
        i = j if len(group) > 1 else i + 1
    return out


# ---------------------------------------------------------------- matching

def cue_words(pname, spec):
    ws = split_name(pname)
    desc = spec.get("description", "") or ""
    if set(ws) & {"start", "origin", "source", "departure", "from", "begin", "initial", "pickup"}:
        ws = ws + ["from"]
    if set(ws) & {"end", "destination", "dest", "arrival", "to", "target", "final", "dropoff"}:
        ws = ws + ["to"]
    return [w for w in ws if w not in STOP or w in ("from", "to")], [stem(w) for w in words(desc)[:25] if w.lower() not in STOP]


def closeness(q, span, cues, desc, weight=None):
    """How strongly the words just before (or after) a span point to this parameter."""
    weight = weight or {}
    before = [w.lower() for w in words(re.split(r"[,;:.?!]\s", q[max(0, span.start - 60):span.start])[-1])][-6:]
    after = [w.lower() for w in words(re.split(r"[,;:.?!(]", q[span.end:span.end + 40])[0])][:4]
    score = 0.0
    for k, w in enumerate(reversed(before)):
        for c in cues:
            r = related(w, c)
            if r:
                score += r * weight.get(c, 1.0) * (1.5 / (1 + k))
        if stem(w) in desc:
            score += 0.3 / (1 + k)
    for k, w in enumerate(after):
        for c in cues:
            r = related(w, c)
            if r:
                score += r * weight.get(c, 1.0) * (1.0 / (1 + k))
        if stem(w) in desc:
            score += 0.2 / (1 + k)
    return score


def coerce(v, ptype, spec):
    if ptype in ("integer",):
        if isinstance(v, (int, float)) and float(v) == int(v):
            return int(v)
        return None
    if ptype in ("float", "number"):
        return float(v) if isinstance(v, (int, float)) else None
    if ptype == "boolean":
        return v if isinstance(v, bool) else None
    if ptype == "string":
        if isinstance(v, (int, float)):
            return None
        return v if isinstance(v, str) else None
    if ptype in ("array", "tuple"):
        if isinstance(v, list):
            it = (spec.get("items") or {}).get("type")
            out = [coerce(x, it, {}) if it else x for x in v]
            return None if any(x is None for x in out) else out
        return None
    if ptype == "dict":
        return v if isinstance(v, dict) else None
    return v


def enum_value(q, spec):
    opts = spec.get("enum") or []
    low = q.lower()
    best = None
    for o in opts:
        if not isinstance(o, str):
            continue
        if re.search(r"\b" + re.escape(o.lower()) + r"\b", low) or re.search(r"\b" + re.escape(o.lower().replace("_", " ")) + r"\b", low):
            if best is None or len(o) > len(best):
                best = o
    if best is None:
        for o in opts:
            if isinstance(o, str) and any(related(w.lower(), o.lower()) >= 0.6 for w in words(q)):
                return o
    return best


def boolean_value(q, pname, spec):
    cues, desc = cue_words(pname, spec)
    low = q.lower()
    hit = any(re.search(r"\b" + re.escape(c) + r"\w*", low) for c in cues if len(c) > 2)
    if not hit:
        return None
    for c in cues:
        if len(c) > 2 and re.search(r"\b(?:no|not|without|exclude|excluding|don't|do not)\s+(?:\w+\s+){0,2}" + re.escape(c), low):
            return False
    return True


def candidates(q):
    nums, quo, nam, exp, phr = numbers(q), quoted(q), names(q), expressions(q), phrases(q)
    dts = dates(q)
    lit = literals(q)
    nums = [n for n in nums if not any(d.start <= n.start and n.end <= d.end for d in dts)]
    nums = [n for n in nums if not any(e.start <= n.start and n.end <= e.end and re.search(r"[a-z]", e.text[n.start - e.start - 1: n.end - e.start + 1] or "") for e in exp)]
    nums = [n for n in nums if not any(l.start <= n.start and n.end <= l.end for l in lit)]
    return lit + dts + content_words(q) +  nums + quo + nam + exp + phr + lists(q, nums) + lists(q, [s for s in nam if "," not in s.value]) + lists(q, quo) + lists(q, content_words(q))


def fill(q, func, avoid=()):
    props = func["parameters"].get("properties", {})
    required = func["parameters"].get("required", [])
    spans = [s for s in candidates(q) if (s.start, s.end) not in avoid]
    args, used = {}, []

    def taken(s):
        return any(not (s.end <= a or s.start >= b) for a, b in used)

    order = sorted(props, key=lambda p: (p not in required, list(props).index(p)))
    share = {}
    for p in props:
        for c in set(cue_words(p, props[p])[0]):
            share[c] = share.get(c, 0) + 1
    weight = {c: 1.0 / n for c, n in share.items()}
    scored = []
    for p in order:
        spec = props[p]
        t = spec.get("type", "string")
        if spec.get("enum"):
            v = enum_value(q, spec)
            if v is not None:
                args[p] = v
            continue
        if t == "boolean":
            v = boolean_value(q, p, spec)
            if v is None and p in required:
                d = re.search(r"default(?:s)?(?: is| to|:)?\s*'?(true|false)", spec.get("description", ""), re.I)
                v = (d.group(1).lower() == "true") if d else True
            if v is not None and (p in required or v):
                args[p] = v
            continue
        cues, desc = cue_words(p, spec)
        for i, s in enumerate(spans):
            if s.kind != "date" and t == "string" and any(x.kind == "date" for x in spans) and re.fullmatch(r"(?:\w+_)?(?:date|day)", p):
                continue
            if s.kind == "date":
                if t != "string":
                    continue
                v = format_date(s.value, spec)
                if not re.search(r"date|day|time|when|start|end|check|from|until|deadline|birth|since", p + " " + spec.get("description", ""), re.I):
                    continue
            elif s.kind == "percent":
                v = int(s.value) if t == "integer" and s.value == int(s.value) else (s.value / 100 if t in ("float", "number") else None)
                if v is None:
                    continue
            else:
                v = coerce(s.value, t, spec)
            if s.kind == "literal" and t not in ("array", "tuple", "dict", "any"):
                continue
            if v is None and t in ("float", "number", "integer") and s.kind == "list":
                continue
            if v is None and t == "string" and s.kind == "list":
                continue
            if v is None and not (t == "string" and s.kind == "number"):
                continue
            if t == "string" and s.kind == "number":
                if not re.search(r"year|id|code|zip|number|phone|date|version|digit", p + " " + spec.get("description", ""), re.I):
                    continue
                v = str(s.value)
            base = {"numword": 0.3, "percent": 0.6, "literal": 1.6, "date": 2.0, "quoted": 1.2, "expr": 1.0, "name": 0.8, "number": 0.6, "phrase": 0.3, "list": 0.9, "word": -0.2}[s.kind]
            if t == "string" and isinstance(v, str) and s.kind in ("name", "word", "phrase"):
                v = re.sub(r"[’']s$", "", v)
            if t == "string" and isinstance(v, str) and s.kind == "quoted":
                v = v.strip("'\" ")
            if t == "string" and isinstance(v, str) and s.kind == "name" and "," in v and re.search(r"\bcity\b", p) and not re.search(r"[A-Z][a-z]+, [A-Z]", spec.get("description", "")):
                continue
            if t == "string" and isinstance(v, str):
                base += 1.2 * value_fit(p, v)
                if s.kind in ("phrase", "name"):
                    base += 0.15 * (len(v.split()) - 1)
            if t == "string" and s.kind == "expr" and not any(c in ("function", "equation", "expression", "formula", "polynomial") for c in cues + desc):
                base -= 1.0
            if t == "string" and s.kind == "phrase" and any(c in ("location", "city", "place", "country", "name") for c in cues):
                base -= 0.1
            score = base + closeness(q, s, cues, desc, weight)
            scored.append((score, -s.start, p, i, v))
    # Greedy assignment: strongest evidence first, each span and parameter used once.
    for score, _, p, i, v in sorted(scored, key=lambda x: (-x[0], -x[1])):
        s = spans[i]
        if p in args or taken(s):
            continue
        if p not in required and score < 1.0:
            continue
        args[p] = v
        used.append((s.start, s.end))
    # Same-typed parameters without distinguishing cues take values in order of mention.
    numeric = [p for p in order if props[p].get("type") in ("integer", "float", "number") and not props[p].get("enum")]
    req_numeric = [p for p in numeric if p in required]
    nums = [s for s in spans if s.kind == "number"]
    if len(req_numeric) >= 2 and len(nums) >= len(req_numeric):
        cue_hits = sum(1 for p in req_numeric if any(closeness(q, s, *cue_words(p, props[p])) >= 0.75 for s in nums))
        if cue_hits < len(req_numeric):
            seq = [s for s in nums][: len(req_numeric)]
            free = [p for p in req_numeric if p not in args]
            spare = [s for s in seq if not taken(s)]
            if free and len(spare) >= len(free):
                for p, s in zip(free, spare):
                    v = coerce(s.value, props[p].get("type"), props[p])
                    if v is not None:
                        args[p] = v
    return {k: args[k] for k in props if k in args}


# ---------------------------------------------------------------- selection

def relevance(q, func):
    qw = [w.lower() for w in words(q) if w.lower() not in STOP and len(w) > 2]
    name = [w for w in split_name(func["name"]) if w not in STOP and len(w) > 1]
    desc = [w.lower() for w in words(func.get("description", "")) if w.lower() not in STOP and len(w) > 2][:30]
    pnames = [w for p in func["parameters"].get("properties", {}) for w in split_name(p) if w not in STOP]
    score = 0.0
    for w in set(qw):
        score += max([related(w, n) * 2.0 for n in name] + [0])
        score += max([related(w, d) * 0.6 for d in desc] + [0])
        score += max([related(w, n) * 0.5 for n in pnames] + [0])
    return score


def clauses(q):
    parts = re.split(r"(?<=[.?!])\s+(?=[A-Z])|;\s*|,?\s+(?:and then|then|also|additionally|as well as|after that|and also|and what about|what about|and how about|how about|and for|and the same for|plus)\s+|,\s+and\s+(?=(?:find|get|calculate|compute|what|how|tell|give|check|book|search|predict|determine|retrieve|fetch|convert|show|list|provide|estimate|identify|play|send|create)\b)", q, flags=re.I)
    return [p for p in parts if p and len(words(p)) >= 2]


def plural_values(q, func):
    """If one required parameter has several values ('for Paris and London'), call once per value."""
    props = func["parameters"].get("properties", {})
    required = func["parameters"].get("required", [])
    base = fill(q, func)
    def kind(t):
        return "num" if t in ("integer", "float", "number") else t
    for p in required:
        spec = props.get(p, {})
        if spec.get("type") in ("array", "tuple", "dict", "boolean") or spec.get("enum"):
            continue
        if sum(kind(props.get(r, {}).get("type")) == kind(spec.get("type")) for r in required) != 1:
            continue
        for s in candidates(q):
            if s.kind != "list" or len(s.value) < 2:
                continue
            vals = [coerce(x, spec.get("type", "string"), spec) for x in s.value]
            if any(v is None for v in vals):
                continue
            if p in base and base[p] not in vals:
                continue
            calls = []
            for v in vals:
                a = dict(base)
                a[p] = v
                calls.append(a)
            return calls
    return [base]


def respectively(q, func):
    """'... of 5 and 10 respectively ...' style parallel requests over numbers."""
    return None


def required_of(f):
    return f["parameters"].get("required", [])


def respectively(q, func, base):
    """'... 20 minutes and 15 minutes respectively' pairs parallel lists item by item."""
    if not re.search(r"\brespectively\b", q, re.I):
        return None
    props = func["parameters"].get("properties", {})
    groups = [s for s in candidates(q) if s.kind == "list" and len(s.value) >= 2]
    sizes = {}
    for g in groups:
        sizes.setdefault(len(g.value), []).append(g)
    for n, gs in sorted(sizes.items(), key=lambda x: -len(x[1])):
        assign = {}
        for g in gs:
            best, bs = None, 0.0
            for p, spec in props.items():
                if p in assign or spec.get("type") in ("array", "tuple", "dict"):
                    continue
                vals = [coerce(x, spec.get("type", "string"), spec) for x in g.value]
                if any(v is None for v in vals):
                    continue
                cues, desc = cue_words(p, spec)
                sc = closeness(q, g, cues, desc) + 0.1
                if sc > bs:
                    best, bs = p, sc
            if best:
                assign[best] = [coerce(x, props[best].get("type", "string"), props[best]) for x in g.value]
        if assign:
            return [{**base, **{p: v[k] for p, v in assign.items()}} for k in range(n)]
    return None


def fanout(q, func, args):
    """One call per item when a list fills a single-valued parameter: 'for Paris and London'."""
    props = func["parameters"].get("properties", {})
    for s in candidates(q):
        if s.kind != "list" or len(s.value) < 2:
            continue
        if not re.search(r"\b(?:and|or)\b", s.text):
            continue
        for p, spec in props.items():
            t = spec.get("type", "string")
            if t in ("array", "tuple", "dict", "boolean") or spec.get("enum"):
                continue
            vals = [coerce(x, t, spec) for x in s.value]
            if any(v is None for v in vals):
                continue
            if p in args and args[p] in vals and all(v not in args.values() for v in vals if v != args[p]):
                return [{**args, p: v} for v in vals]
    return [args]


def predict(messages, functions):
    turn = messages[-1] if messages and isinstance(messages[-1], list) else messages
    q = " ".join(m["content"] for m in turn if m.get("role") == "user")
    if not functions:
        return []
    best = max(functions, key=lambda f: relevance(q, f))
    if relevance(q, best) < 1.4:
        return []
    parts = []
    for part in clauses(q) or [q]:
        cut = None
        for m in re.finditer(r"\s+and\s+(?:the\s+)?", part):
            left, right = part[:m.start()], part[m.end():]
            if len(words(left)) < 2 or len(words(right)) < 2:
                continue
            fl = max(functions, key=lambda f: relevance(left, f))
            fr = max(functions, key=lambda f: relevance(right, f))
            if fl["name"] != fr["name"] and relevance(left, fl) >= 1.4 and relevance(right, fr) >= 2.0 and relevance(right, fr) > relevance(right, fl) + 1:
                cut = m
                break
        if cut:
            parts += [part[:cut.start()], part[cut.end():]]
        else:
            parts.append(part)
    calls = []
    for part in parts:
        f = max(functions, key=lambda f: relevance(part, f))
        prev = calls[-1] if calls else None
        if relevance(part, f) >= 1.4 and (prev is None or f["name"] != prev["name"] or len(words(part)) > 5):
            args = fill(part, f)
            if prev is None:
                whole = fill(q, f)
                for r in required_of(f):
                    if r not in args and r in whole:
                        args[r] = whole[r]
            elif prev["name"] == f["name"]:
                if args == {k: v for k, v in prev["arguments"].items() if k in args}:
                    continue
                args = {**prev["arguments"], **args}
            else:
                for r in required_of(f):
                    if r not in args:
                        for c in reversed(calls):
                            if r in c["arguments"]:
                                args[r] = c["arguments"][r]
                                break
            calls.append({"name": f["name"], "arguments": args})
        elif prev is not None:
            pf = next(x for x in functions if x["name"] == prev["name"])
            new = {k: v for k, v in fill(part, pf).items() if not isinstance(v, bool)}
            if not new:
                continue
            if any(k in prev["arguments"] and prev["arguments"][k] != v for k, v in new.items()):
                calls.append({"name": prev["name"], "arguments": {**prev["arguments"], **new}})
            else:
                prev["arguments"].update(new)
    if not calls:
        calls = [{"name": best["name"], "arguments": fill(q, best)}]
    named = [c["name"] for c in calls]
    for f in functions:
        core = [w for w in split_name(f["name"].split(".")[-1]) if w not in STOP and len(w) > 2 and w not in ("get", "calculate", "find", "compute")]
        if f["name"] in named or not core:
            continue
        if all(re.search(r"\b" + re.escape(w), q, re.I) for w in core) and len(set(f["name"].split(".")[0] for f in functions)) <= len(functions):
            args = fill(q, f)
            for r in required_of(f):
                if r not in args:
                    for c in reversed(calls):
                        if r in c["arguments"]:
                            args[r] = c["arguments"][r]
                            break
            if all(r in args for r in required_of(f)) and len(calls) >= 1 and re.search(r"\b(?:and|also|both)\b", q, re.I):
                calls.append({"name": f["name"], "arguments": args})
    out = []
    for c in calls:
        f = next(x for x in functions if x["name"] == c["name"])
        part = q if len(calls) == 1 else None
        many = respectively(q, f, c["arguments"]) if len(calls) == 1 else None
        if many:
            out.extend({"name": c["name"], "arguments": a} for a in many)
            continue
        src = q if len(calls) == 1 else next((p for p in clauses(q) if relevance(p, f) >= 1.4), q)
        out.extend({"name": c["name"], "arguments": a} for a in fanout(src, f, c["arguments"]))
    out = [c for c in out if all(r in c["arguments"] for r in required_of(next(f for f in functions if f["name"] == c["name"])))]
    return out
