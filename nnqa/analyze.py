"""Question analysis: class, answer type, lexical answer type (LAT), entities, key terms, options."""
import re
from dataclasses import dataclass, field
from .text import content, words, STOP

AUX = r"(?:is|are|was|were|do|does|did|can|could|has|have|had|will|would|should|shall|may|might|must)"

PLACE_LATS = set("""country countries city cities town capital state states province region continent island islands river
rivers lake lakes mountain mountains ocean sea desert place county village nation location area district
peninsula valley bay strait border kingdom republic empire planet moon star galaxy""".split())
PERSON_LATS = set("""person people man woman president king queen emperor author writer poet novelist composer painter
artist scientist physicist chemist biologist mathematician philosopher inventor actor actress singer musician
director leader founder player explorer general ruler monarch pope prime minister chancellor saint god goddess
astronaut architect economist engineer politician dictator pharaoh son daughter father mother wife husband
brother sister character whom""".split())
ORG_LATS = set("""company team band organization organisation university college school party club group
corporation agency army navy airline newspaper magazine network league""".split())
WORK_LATS = set("""book novel film movie song album play opera poem painting series show symphony game work""".split())
DATE_LATS = set("year date day century decade month era".split())
NUMBER_WORDS = ("how many", "how much", "how long", "how far", "how old", "how tall", "how high", "how big",
                "how large", "how deep", "how wide", "how heavy", "how fast", "what percentage", "what percent",
                "what is the population", "what was the population", "how often")


@dataclass
class Question:
    text: str
    qclass: str = "factoid"       # factoid definition explanation howto yesno compute choice
    atype: str = "THING"          # PERSON PLACE ORG WORK DATE NUMBER THING
    lat: str = ""
    terms: list = field(default_factory=list)      # stemmed content tokens
    entities: list = field(default_factory=list)   # surface strings of named things in the question
    subject: str = ""                              # main entity for definition / yes-no / compute
    options: list = field(default_factory=list)    # (label, text) for multiple choice
    stem: str = ""                                 # question without options
    wh: str = ""


_cap_span = re.compile(r"(?:[A-Z][\w'’.-]*|\d+)(?:\s+(?:(?:of|the|de|la|le|von|van|der|del|da|du|and|&|y)\s+)*(?:[A-Z][\w'’.-]*|\d+))*")


def entities(q):
    ents = []
    for m in re.finditer(r"[\"“']([^\"”']{2,80})[\"”']", q):
        ents.append(m.group(1))
    for m in _cap_span.finditer(q):
        s = m.group(0).strip(" .'’")
        first = s.split()[0].lower() if s else ""
        if m.start() == 0 or q[:m.start()].rstrip().endswith(("?", ".", "!")):
            # sentence-initial capital: drop a leading question/aux word
            parts = s.split()
            while parts and (parts[0].lower() in STOP or parts[0].lower() in ("name", "which", "what", "who", "list", "give", "tell", "explain", "describe", "define", "did", "does", "do", "in")):
                parts = parts[1:]
            s = " ".join(parts)
        if not s or s.lower() in STOP or (len(s) == 1 and not s.isdigit()):
            continue
        if re.fullmatch(r"\d+", s) and len(s) != 4:
            continue
        ents.append(s)
    out = []
    for e in ents:
        parts = [e]
        if " and " in e:
            parts = [p.strip() for p in re.split(r"\s+and\s+(?:the\s+)?", e) if p.strip()]
        for p in parts:
            p = re.sub(r"'s$|’s$", "", p)
            if p and p not in out:
                out.append(p)
    return out


def parse_options(q):
    """Inline options like 'A) x B) y', '(A) x (B) y', 'A. x\nB. y'."""
    pat = re.compile(r"(?:^|\s|\n)\(?([A-Ea-e1-5])[\).:]\s+")
    ms = list(pat.finditer(q))
    if len(ms) < 2:
        return q, []
    labels = [m.group(1).upper() for m in ms]
    expect = "ABCDE" if labels[0] in "ABCDE" else "12345"
    if labels != list(expect[:len(labels)]):
        return q, []
    opts = []
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(q)
        opts.append((labels[i], q[m.end():end].strip().rstrip(",;")))
    return q[:ms[0].start()].strip(), opts


LAT_KNOWN = None


def lat_of(ql):
    global LAT_KNOWN
    if LAT_KNOWN is None:
        LAT_KNOWN = PLACE_LATS | PERSON_LATS | ORG_LATS | WORK_LATS | DATE_LATS | set("element gas language currency animal plant organ bone metal color colour disease instrument sport range".split())
    m0 = re.search(r"\b(?:which|what|name the)\s+([a-z-]+)(?:\s+([a-z-]+))?", ql)
    if m0 and m0.group(1) not in STOP and m0.group(1) not in ("is", "was", "are", "were", "did", "does", "do", "kind", "type", "sort"):
        a, b = m0.group(1), m0.group(2) or ""
        if b in LAT_KNOWN:
            return b
        return a
    m = re.search(r"\b(?:which|what|name the|in which|in what|of which|of what|on which|at which)\s+((?:[a-z-]+\s+){0,2}?[a-z-]+)\b(?=\s+(?:" + AUX + r"|did|had|has|of|in|was|were|is|are|does|do|that|first|[a-z]+ed\b)|\?|$)", ql)
    if m:
        head = m.group(1).split()[-1]
        if head not in STOP:
            return head
    m = re.search(r"\b(?:what|which) (?:is|was|are|were) the (?:name of the )?((?:[a-z-]+ ){0,2}?[a-z-]+) (?:of|in|that|who|which|for|to|by|on)\b", ql)
    if m:
        return m.group(1).split()[-1]
    return ""


def classify(qtext):
    q = Question(text=qtext.strip())
    stem_, opts = parse_options(q.text)
    q.stem, q.options = stem_, opts
    s = stem_.strip()
    ql = s.lower().replace("’", "'")
    ql = re.sub(r"\s+", " ", ql)
    q.entities = entities(s)
    q.terms = content(s)
    first = ql.split()[0] if ql.split() else ""
    q.wh = first

    if opts:
        q.qclass = "choice"
    elif re.match(r"^(what is|what's|what are|what was|what were|how much is|calculate|compute|evaluate)\s*[\d(][\d\s+\-*/().^x×÷%,]*[\d)]\s*\??$", ql) or re.fullmatch(r"[\d\s+\-*/().^x×÷%,]+[=?]*", ql):
        q.qclass = "compute"
    elif re.search(r"\b(how many (years|decades|centuries|days) (apart|between|before|after|earlier|later|older|younger|passed|elapsed|separate))|\b(how much (older|younger|taller|longer|larger|bigger|higher|more))|\bhow many (more|fewer)\b|\b(which|who) (is|was|came|comes|has|had|were|are|lived|died|happened|occurred|appeared) (first|earlier|later|older|younger|taller|longer|larger|bigger|higher|heavier|smaller|shorter|more|less|faster|deeper)\b|\b(older|younger|taller|longer|larger|bigger|higher|heavier|smaller|shorter|deeper|earlier|later|first)\b.*\bor\b|\b(before|after) (or|than)\b|\bdifference between\b.*\b(born|founded|year|years|height|population)\b|\bhow old was\b.*\bwhen\b|\bcombined\b|\bin total\b", ql) and (re.search(r"\band\b|\bor\b|\bwhen\b|\bthan\b|\bcombined\b|\bafter\b|\bbefore\b", ql)):
        q.qclass = "compute"
    elif re.match(r"^(was|were)\b.*\b(before|after|earlier|later|older|younger|taller|longer|larger|bigger)\b", ql) and len(q.entities) >= 2:
        q.qclass = "compute"
    elif re.match(r"^(how (do|can|could|would|should) (i|you|we|one)|how to|what('s| is) the (command|option|flag|way|best way) to|which (command|option|flag)|what (command|option|flag))\b", ql):
        q.qclass = "howto"
    elif re.match(r"^(why|explain|describe how|how (does|do|did|is|are|was|were|can|could)\b)", ql) and not re.match(r"^how (is|are|was|were) \w+ (pronounced|spelled)", ql) and not re.match(r"^how (is|are|was|were|does|do|did) .*\b(many|much|old|long|tall|far|big)\b", ql):
        q.qclass = "explanation"
    elif re.match(r"^what (causes|caused|happens|happened|is the (reason|purpose|function|role|difference|cause|significance|effect|importance)|are the (reasons|causes|effects|functions|differences|main))\b", ql) or re.match(r"^(what|how) (makes|made|led to|leads to)\b", ql):
        q.qclass = "explanation"
    elif re.match(r"^(define|what does .* (mean|stand for)|what is meant by|what('s| is| are| was| were) (a |an |the )?[\w\s'-]{1,60}\??$|who (is|was|were|are) [\w\s.'-]{1,60}\??$|meaning of)", ql) and not re.search(r"\b(of|in|on|at|by|for|from|with|to|that|which|who|when|during|first|last|best|most|least|capital|name|called|\w{3,}est)\b", re.sub(r"^(what|who)('s| is| are| was| were)( a| an| the)? ", "", ql)):
        q.qclass = "definition"
    elif re.match(r"^" + AUX + r"\b", ql) or re.match(r"^(isn't|aren't|wasn't|didn't|doesn't|don't|haven't|hasn't)\b", ql):
        q.qclass = "yesno"
    else:
        q.qclass = "factoid"

    # answer type
    lat = lat_of(ql)
    q.lat = lat
    if re.match(r"^(when|what year|in what year|in which year|what date|on what date|which year|what century|in which century|in what century|what decade)\b", ql) or lat in DATE_LATS or re.search(r"\bwhat year\b|\bwhich year\b|\bin what year\b", ql):
        q.atype = "DATE"
    elif any(ql.startswith(w) or (" " + w + " ") in (" " + ql + " ") for w in NUMBER_WORDS) or lat in ("number", "population", "amount", "percentage", "height", "length", "distance", "speed", "temperature", "age", "weight", "area", "size", "point", "density", "mass", "depth", "diameter", "radius", "altitude", "elevation", "cost", "price", "score", "total") or re.search(r"\b(boiling|melting|freezing) point\b", ql):
        q.atype = "NUMBER"
    elif first in ("who", "whom", "whose") or lat in PERSON_LATS:
        q.atype = "PERSON"
    elif first == "where" or lat in PLACE_LATS:
        q.atype = "PLACE"
    elif lat in ORG_LATS:
        q.atype = "ORG"
    elif lat in WORK_LATS:
        q.atype = "WORK"
    else:
        q.atype = "THING"

    # subject: longest entity, else noun phrase after "what is"
    if q.qclass == "definition":
        m = re.match(r"^(?:define|what does|what is meant by|what(?:'s| is| are| was| were)|who(?:'s| is| are| was| were)|meaning of)\s+(?:a |an |the )?(.*?)(?:\s+(?:mean|stand for))?\s*\??$", s, re.I)
        q.subject = (m.group(1) if m else s).strip(" ?\"'")
    elif q.entities:
        q.subject = max(q.entities, key=len)
    return q
