"""Computation over cited facts: ages at any dated event, durations, differences and orderings across
two articles. Every fact comes from a named article's opening passage (or a passage of that article) and
is cited; the arithmetic is shown. If a fact is missing or ambiguous, refuse.

Date facts are read from Wikipedia lead sentences. The local dump lost the dash in many ranges
("4 June 173829 January 1820"), so ranges are repaired before parsing.
"""
import re
from . import search

MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
MONTHN = {m.lower(): i + 1 for i, m in enumerate(MONTHS.split("|"))}
DATE = (r"(?:(?P<d1>\d{1,2}) (?P<m1>" + MONTHS + r"),? (?P<y1>\d{3,4})"
        r"|(?P<m2>" + MONTHS + r") (?P<d2>\d{1,2}),? (?P<y2>\d{3,4})"
        r"|(?P<m3>" + MONTHS + r") (?P<y3>\d{3,4})"
        r"|(?P<y4>\d{3,4}))")
RE_DATE = re.compile(r"\b" + DATE + r"\b(?!\s*(?:km|m|kg|people|men|soldiers|%))")
BC = re.compile(r"\b(BC|BCE)\b")


def fix_ranges(t):
    """Repair ranges whose dash was lost: '4 June 173829 January 1820' -> '4 June 1738 – 29 January 1820',
    'April 1117, 1970' -> 'April 11–17, 1970'."""
    t = re.sub(r"(\d{4})(\d{1,2}) (" + MONTHS + r")\b", r"\1 – \2 \3", t)
    t = re.sub(r"(\d{4})(" + MONTHS + r")\b", r"\1 – \2", t)
    t = re.sub(r"\b(" + MONTHS + r") (\d{1,2})(\d{2}), (\d{4})\b", lambda m: f"{m.group(1)} {m.group(2)}–{m.group(3)}, {m.group(4)}"
               if int(m.group(2)) < int(m.group(3)) <= 31 else m.group(0), t)
    return t


def to_date(m):
    g = m.groupdict()
    if g["y1"]:
        return (int(g["y1"]), MONTHN[g["m1"].lower()], int(g["d1"]))
    if g["y2"]:
        return (int(g["y2"]), MONTHN[g["m2"].lower()], int(g["d2"]))
    if g["y3"]:
        return (int(g["y3"]), MONTHN[g["m3"].lower()], None)
    return (int(g["y4"]), None, None)


def dates_in(text):
    return [(to_date(m), m.start(), m.end()) for m in RE_DATE.finditer(text) if 100 <= to_date(m)[0] <= 2030]


def fmt(d):
    y, m, dd = d
    names = MONTHS.split("|")
    return " ".join(x for x in [str(dd) if dd else "", names[m - 1] if m else "", str(y)] if x)


def years_between(a, b):
    """Whole years from a to b; None if the order within the year is unknown and matters."""
    y = b[0] - a[0]
    if a[1] and b[1]:
        if (b[1], b[2] or 0) < (a[1], a[2] or 0):
            y -= 1
        elif (b[1] == a[1]) and (a[2] is None or b[2] is None):
            return None
        return y
    return None


# ------------------------------------------------------------------ fact extraction from an article lead
class Fact:
    def __init__(self, name, what, date, hit, sentence):
        self.name, self.what, self.date, self.hit, self.sentence = name, what, date, hit, sentence


def lead_of(api, name, lat=""):
    """(article, lead passage hit, first two sentences) for a name; tries 'name lat' too ('the Tang' + dynasty)."""
    tries = []
    for l in (lat if isinstance(lat, (list, tuple)) else [lat]):
        if l and l.lower() not in name.lower() and len(name.split()) == 1:
            tries.append(f"{name} {l}")  # "the Tang" in a question about dynasties is the Tang dynasty
    tries.append(name)
    if len(name.split()) == 1 and name[:1].isupper():
        a = person_by_surname(api, name)
        if a:
            tries.append(a)
    for t in tries:
        art = api.find_article(t) or api.resolve_entity(t)
        if art:
            h, ss = api.lead_sentences(art["aid"], 2)
            if ss and re.search(r"\bmay (also )?refer to\b|\bcan refer to\b", ss[0]):
                continue
            # a film, song or book about the thing is not the thing
            if ss and (re.search(r"\((?:\d{4} )?(?:film|novel|song|album|TV series|video game|play|book|band|musical)\)", art["t"])
                       or re.search(r"\b(?:is|was) an? (?:\d{4} )?(?:[A-Z]\w+ )?(?:film|novel|song|album|video game|television series|play|musical|documentary)\b", ss[0][:200])):
                continue
            if ss:
                return art, h, [fix_ranges(s) for s in ss]
    return None, None, []


def person_by_surname(api, name):
    """'Robespierre' -> 'Maximilien Robespierre' when one person article clearly dominates."""
    W = search.wiki()
    found = {}
    for h in W.search(f"{name}^3", k=30, must=name):
        t = h["t"]
        base = t.split(" (")[0].split()
        if h.get("i") == 0 and base[-1] == name and len(base) <= 4 and all(w[:1].isupper() for w in base) and "(" not in t:
            arts = W.title(t)
            if arts:
                found[t] = max(a["end"] - a["first"] for a in arts)
    if not found:
        return None
    ranked = sorted(found.items(), key=lambda x: -x[1])
    if len(ranked) > 1 and ranked[1][1] * 3 > ranked[0][1]:
        return None
    return ranked[0][0]


def life(api, name):
    """Birth, death and other lead-parenthesis events: {'born': d, 'died': d, 'disappeared': d, ...}."""
    art, h, ss = lead_of(api, name)
    if not ss:
        return None
    s0 = ss[0][:600]
    m = re.search(r"\(([^()]*)\)", s0)
    if not m or BC.search(m.group(1)):
        return None
    inner = m.group(1)
    out = {}
    for key, pat in (("born", r"\bborn\b"), ("died", r"\b(?:died|d\.)\b"), ("disappeared", r"\bdisappeared\b"),
                     ("declared dead", r"\bdeclared dead\b")):
        mm = re.search(pat + r"[^;]*?" + DATE, inner)
        if mm:
            out[key] = to_date(mm)
    if "born" not in out:
        rng = re.search(DATE + r"\s*[–-]\s*", inner)
        ds = dates_in(inner)
        if rng and len(ds) >= 2:
            out["born"], out["died"] = ds[0][0], ds[1][0]
        elif re.search(r"^\s*[–-]\s*", inner.split(";")[-1]) and ds:
            out["died"] = ds[-1][0]
    if not out:
        return None
    return out, h, ss[0]


def period(api, name, lat=""):
    """Start and end of a reign, dynasty, era or event: 'from 1368 to 1644', '(1760–1820)', first date."""
    art, h, ss = lead_of(api, name, lat)
    if not ss:
        return None
    text = " ".join(ss)
    m = re.search(r"\bfrom " + DATE + r"\s+(?:to|until|till|through)\s+(?:(?:his|her|its) death in\s+)?" + DATE.replace("?P<", "?P<b_"), text)
    if m:
        g = m.groupdict()
        a = to_date(m)
        sub = {k[2:]: v for k, v in g.items() if k.startswith("b_")}
        b = to_date(type("M", (), {"groupdict": lambda self: sub})())
        return a, b, h, ss[0] if ss[0] in text[:m.end()] else text[:m.end() + 40]
    m = re.search(r"\b(?:between|in) (\d{3,4})\s*(?:and|–|-)\s*(\d{3,4})\b", text)
    if m and int(m.group(2)) > int(m.group(1)):
        return (int(m.group(1)), None, None), (int(m.group(2)), None, None), h, ss[0]
    ds = dates_in(ss[0])
    if ds:
        first = ds[0][0]
        rng = re.search(r"[–-]\s*", ss[0][ds[0][2]:ds[0][2] + 4])
        second = ds[1][0] if (len(ds) > 1 and rng) else None
        return first, second, h, ss[0]
    return None


# ------------------------------------------------------------------ question patterns
def _clean(x):
    x = re.sub(r"^(?:the|a|an)\s+", "", x.strip(" ?.,"), flags=re.I)
    x = re.sub(r"\s+(?:began|begin|started|start|ended|end|happened|occurred|took place|was signed|was founded|founded|established|built|signed|came|voyage|flight)$", "", x, flags=re.I)
    return x.strip()


DEATHLIKE = r"(?:died|was executed|was killed|was assassinated|was murdered|was beheaded|was guillotined|was hanged|passed away|was put to death)"


def solve(api, q):
    """Returns an answer dict, or None when the question is not one of these shapes (so the caller can try
    other routes), or a refusal dict when the shape is known but a fact is missing."""
    t = q.stem.strip().rstrip("?")
    tl = t.lower()
    cite = api.cite
    lat = [w for w in re.findall(r"[a-z]+", tl) if w in ("dynasty", "caliphate", "empire", "war", "revolution", "treaty", "shogunate", "kingdom", "mission", "disaster", "battle", "period", "era", "republic")] or [q.lat or ""]

    def ok(text, conf, facts):
        cits = []
        for f in facts:
            c = cite(f.hit)
            if c not in cits:
                cits.append(c)
        quotes = "; ".join(f'{f.name}: {f.what} {fmt(f.date)} ("{f.sentence[:220]}" [{cite(f.hit)}])' for f in facts)
        return {"answer": f"{text} {quotes}", "refused": False, "confidence": conf, "citations": cits, "route": "compute2"}

    def no(why):
        return {"answer": "", "refused": True, "confidence": 0.0, "citations": [], "route": "compute2", "why": why}

    # 1) age at death or at a lead-dated event: "How old was X when he was executed / she disappeared"
    m = re.match(r"^(?:about )?how old was (.+?) when (?:he|she|they|it) (.+?)(?: in (\d{4}))?$", t, re.I)
    if m:
        name, event, year = m.group(1), m.group(2).lower(), m.group(3)
        L = life(api, name)
        if not L:
            return no("no birth date")
        dates, h, s0 = L
        born = dates.get("born")
        if not born:
            return no("no birth date")
        when = None
        if re.match(DEATHLIKE + r"\b", event) or event in ("died", "passed away"):
            when = dates.get("died")
            what = "died"
        elif event.startswith("disappeared"):
            when, what = dates.get("disappeared"), "disappeared"
        else:
            what = event
            # an event elsewhere in the article: a sentence with the event's verb and a full date (in the given year)
            verb = event.split()[0]
            root = verb[:4]
            art, hh, ss = lead_of(api, name)
            W = search.wiki()
            hits = W.search(f"{event} {year or ''}", k=8, lo=art["first"], hi=art["end"]) if art else []
            from .text import content
            ev_words = [w for w in content(event) if w[:4] != root]
            for ph in hits:
                for sent in api.sentences(fix_ranges(ph["x"])):
                    sl = sent.lower()
                    if root not in sl and not (year and ev_words and any(w in content(sent) for w in ev_words)):
                        continue
                    for d, a, b in dates_in(sent):
                        if d[1] and d[2] and (not year or d[0] == int(year)):
                            when, h2, s2 = d, ph, sent
                            break
                    if when:
                        break
                if when:
                    break
            if when:
                age = years_between(born, when)
                if age is None:
                    return no("event date too coarse")
                f1 = Fact(name, "born", born, h, s0)
                f2 = Fact(name, what, when, h2, s2)
                return ok(f"{age} years old (born {fmt(born)}, {what} {fmt(when)}).", 0.85, [f1, f2])
            return no("no dated event")
        if not when:
            return no("no date for the event")
        age = years_between(born, when)
        if age is None:
            return no("dates too coarse")
        f = Fact(name, f"born {fmt(born)},", when, h, s0)
        f.what = f"born {fmt(born)}, {what}"
        return ok(f"{age} years old.", 0.9, [f])

    # 2) durations: "How many years did X reign/last/rule", "How long did X last, in years"
    m = re.match(r"^(?:about |roughly )?(?:for )?(?:how many years|how long) did (?:the )?(.+?) (reign|rule|last|exist|govern|survive|endure|continue)(?: .*)?$", t, re.I) \
        or re.match(r"^(?:for )?(?:roughly |about )?how many years did (?:the )?(.+?) (rule|reign|last)\b.*$", t, re.I)
    if m:
        name = _clean(m.group(1))
        P = None
        if m.group(2).lower() in ("reign", "rule") and not re.search(r"dynasty|empire|caliphate|shogunate|kingdom", name, re.I):
            art, h, ss = lead_of(api, name)
            if ss:
                text = " ".join(ss)
                mm = re.search(r"\bfrom " + DATE + r"\s+(?:to|until)\s+(?:(?:his|her) death(?: in| on)?\s+)?" + DATE.replace("?P<", "?P<b_"), text)
                if mm:
                    g = mm.groupdict()
                    sub = {k[2:]: v for k, v in g.items() if k.startswith("b_")}
                    a = to_date(mm)
                    b = to_date(type("M", (), {"groupdict": lambda self: sub})())
                    P = (a, b, h, ss[0])
        if P is None:
            P = period(api, name, lat)
        if not P or not P[1]:
            return no("no start and end dates")
        a, b, h, s = P
        yrs = years_between(a, b)
        approx = ""
        if yrs is None:
            yrs = b[0] - a[0]
            approx = "about "
        return ok(f"{approx}{yrs} years ({fmt(a)} to {fmt(b)}).", 0.8 if approx else 0.85,
                  [Fact(name, "from", a, h, s), Fact(name, "to", b, h, s)])

    # 3) differences: "How many years after A (began) did B (start)?", "between A and B", "before"
    m = (re.match(r"^how many years (after|before) (?:the )?(.+?) (?:did|was|were) (?:the )?(.+?)$", t, re.I)
         or re.match(r"^how many years (?:passed |elapsed |were there )?(between) (?:the )?(.+?) and (?:the )?(.+?)$", t, re.I))
    if m:
        a_name, b_name = _clean(m.group(2)), _clean(m.group(3))
        a_end = bool(re.search(r"\b(ended|end)\b", m.group(2)))
        b_end = bool(re.search(r"\b(ended|end)\b", m.group(3)))
        A, B = event_date(api, a_name, lat, a_end), event_date(api, b_name, lat, b_end)
        if not A or not B:
            return no("missing an event date")
        diff = abs(B.date[0] - A.date[0])
        return ok(f"{diff} years.", 0.8, [A, B])

    # 4) orderings: "Which came first, A or B", "Who was born first, A or B", "Was A before B"
    m = re.match(r"^(?:which|what|who)\b.*?\b(came|was born|was founded|happened|began|started|occurred|died|ended|lived|was)? ?(first|earlier|later|last|older|younger)\b,?\s*(?:the )?(.+?) or (?:the )?(.+?)$", t, re.I)
    if m:
        a_name, b_name = _clean(m.group(3)), _clean(m.group(4))
        verb = (m.group(1) or "").lower()
        order = m.group(2).lower()
        person = "born" in verb or order in ("older", "younger") or q.atype == "PERSON"
        if re.search(r"\b(died|lived)\b.*\b(younger|older|longer|shorter)\b|\blived (longer|shorter)\b|\bdied (younger|older)\b", tl):
            La, Lb = life(api, a_name), life(api, b_name)
            if not (La and Lb and "born" in La[0] and "died" in La[0] and "born" in Lb[0] and "died" in Lb[0]):
                return no("missing a lifespan")
            aa, ab = years_between(La[0]["born"], La[0]["died"]), years_between(Lb[0]["born"], Lb[0]["died"])
            if aa is None or ab is None or aa == ab:
                return no("lifespans too close or too coarse")
            want_long = bool(re.search(r"older|longer", tl))
            pick = a_name if (aa > ab) == want_long else b_name
            FA = Fact(a_name, f"born {fmt(La[0]['born'])}, died", La[0]["died"], La[1], La[2])
            FB = Fact(b_name, f"born {fmt(Lb[0]['born'])}, died", Lb[0]["died"], Lb[1], Lb[2])
            return ok(f"{pick} ({a_name} lived {aa} years, {b_name} {ab}).", 0.85, [FA, FB] if pick == a_name else [FB, FA])
        if person:
            A, B = life_fact(api, a_name, "born"), life_fact(api, b_name, "born")
            if verb == "died":
                A, B = life_fact(api, a_name, "died"), life_fact(api, b_name, "died")
        else:
            A, B = event_date(api, a_name, lat, False), event_date(api, b_name, lat, False)
        if not A or not B or A.date[0] == B.date[0] and not (A.date[1] and B.date[1]):
            return no("missing or tied dates")
        if A.date == B.date:
            return ok(f"Neither: both on the same date, {fmt(A.date)}.", 0.8, [A, B])
        if not (A.date[1] and B.date[1]) and A.date[0] == B.date[0]:
            return no("same year, order unknown")
        a_first = A.date < B.date if (A.date[1] and B.date[1]) else A.date[0] < B.date[0]
        want_first = order in ("first", "earlier", "older")
        pick = A.name if a_first == want_first else B.name
        return ok(f"{pick}.", 0.8, [A, B] if pick == A.name else [B, A])
    return None


def life_fact(api, name, key):
    L = life(api, name)
    if not L or key not in L[0]:
        return None
    return Fact(name, key, L[0][key], L[1], L[2])


def event_date(api, name, lat, end=False):
    L = life(api, name)
    if L and "born" in L[0] and not end:
        pass
    P = period(api, name, lat)
    if not P:
        return None
    a, b, h, s = P
    if end:
        if not b:
            return None
        return Fact(name, "ended", b, h, s)
    return Fact(name, "date", a, h, s)
