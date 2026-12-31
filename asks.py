"""Message-level mechanisms for multi-skill requests.

- story(s): is a sentence a story event (any case, with or without "Later,")?
- puzzle(text): solve a truth-teller puzzle. Claims are read verb-agnostically: "<name> <verb>s
  [us] [that] <proposition>", where the proposition is written in a small normal form (T/F).
- pq(phrase): answer a puzzle question or noun phrase from the solved puzzle.
- bearing(clause): does a clause carry a value (number, list, quote, reference, memory, entity)?
  Clauses that fail to parse and carry no value are pleasantries and are skipped.
"""
import re

STOPN = {"everyone", "everybody", "each", "some", "who", "which", "how", "the", "one", "it", "they", "he", "she",
         "nobody", "all", "both", "and", "of", "them", "people", "person", "that", "this", "is", "are", "exactly",
         "either", "neither", "here", "below", "rest", "knights", "knaves", "island", "only", "so", "then"}


def tf(s):
    """Rewrite truth/lie wording into T and F tokens; sets of people become TS and FS."""
    s = " " + s.lower().replace("teh", "the").replace(" r ", " are ") + " "
    R = [(r"\b(?:is|are|am|be) (?:(both|all) )?(?:an? )?(?:honest|truthful|truth-?tellers?|knights?)\b", r" \1 t "),
         (r"\b(?:is|are|am|be) (?:(both|all) )?(?:an? )?(?:liars?|lying|knaves?|dishonest)\b", r" \1 f "),
         (r"\b(?:honest (?:people|ones|persons)|truth-?tellers|knights|people who (?:always )?tell the truth|ones who tell the truth)\b", " ts "),
         (r"\b(?:liars|knaves|people who (?:always )?lie|dishonest (?:people|ones)|ones who lie)\b", " fs "),
         (r"\b(?:(?:is|are|am) )?(?:always )?(?:tells?|telling) the truth\b", " t "),
         (r"\b(?:always )?(?:lies|lie|lying)\b", " f "),
         (r"\b(?:the |only )+(?:honest (?:one|person)|truth-?teller|knight|truthful one)\b", " the t one "),
         (r"\b(?:the |only )+(?:liar|knave|dishonest one)\b", " the f one "),
         (r"\b(?:honest|truthful|an? truth-?teller|an? knight)\b", " t "), (r"\b(?:an? liar|an? knave|dishonest)\b", " f ")]
    for p, r in R:
        s = re.sub(p, r, s)
    return re.sub(r"\s+", " ", s).replace(" 's", "'s").strip()


N = r"([a-z]+)"
PROPS = [
    (r"exactly one of N and N (T|F)", lambda v, a, b, t: (v[a] == t) + (v[b] == t) == 1),
    (r"(?:both )?N and N (?:are )?(?:both )?(T|F)", lambda v, a, b, t: v[a] == t and v[b] == t),
    (r"neither N nor N (?:is )?(T|F)", lambda v, a, b, t: v[a] != t and v[b] != t),
    (r"at least one of N and N (T|F)", lambda v, a, b, t: v[a] == t or v[b] == t),
    (r"N and N are (?:the same|of the same) (?:kind|type)", lambda v, a, b: v[a] == v[b]),
    (r"N and N are (?:different|not the same|of different) (?:kinds?|types?)", lambda v, a, b: v[a] != v[b]),
    (r"N (T|F)", lambda v, a, t: v[a] == t),
]
PROPS = [(re.compile(p.replace("N", N).replace("(T|F)", "(t|f)")), f) for p, f in PROPS]


def prop(s):
    """A proposition as (function, names, truth) or None."""
    for p, f in PROPS:
        m = p.fullmatch(s)
        if m:
            g = list(m.groups())
            if any(x in STOPN for x in g if x not in ("t", "f")):
                return None
            args = [x == "t" if x in ("t", "f") else x for x in g]
            return f, [x for x in g if x not in ("t", "f")], args
    return None


def puzzle(text, me="Me", tool=None):
    """Return the unique assignment {name: honest} or None."""
    text = re.sub(r"\bI\b", me, re.sub(r"\bI(?:'m| am)\b", me + " is", text))
    cons, names, said = [], set(), set()

    def take(sent):
        sent = re.sub(r"^(?:(?:and|but|also|then|so|finally|meanwhile|however|plus|while)\b,?\s*)+", "", sent.strip(" ,.!?;"))
        m = re.fullmatch(r"([a-z]+) (?:also )?(?:\w+s|said|told us|say|tell you|claim|insist)(?: us| me| you)?(?: that)? (.+)", sent)
        if m and m.group(1) not in STOPN:
            p = prop(m.group(2))
            if p:
                f, ns, args = p
                neg = m.group(0).split()[1] in ("denies", "doubts")
                cons.append(lambda v, sp=m.group(1), f=f, args=args, neg=neg: v[sp] == (f(v, *args) != neg))
                names.update([m.group(1), *ns])
                return True
        m = re.fullmatch(r"([a-z]+) (t|f)", sent)
        if m and m.group(1) not in STOPN:
            cons.append(lambda v, a=m.group(1), t=m.group(2) == "t": v[a] == t)
            names.add(m.group(1))
            said.add(m.group(1))
            return True

    for sent in re.split(r"(?<=[.?!;\n])\s*|:\s+", text):
        sent = tf(sent)
        if not take(sent):
            for piece in re.split(r",\s*|\s+(?:and|but|while|whereas)\s+", sent):
                take(piece)
    for k, v in (tool or {}).items():
        if k.lower() in ("honest", "truthful", "truth_teller", "truthteller", "liar", "dishonest") and isinstance(v, str):
            cons.append(lambda d, a=v.lower(), t=k.lower() not in ("liar", "dishonest"): d[a] == t)
            names.add(v.lower())
    if me.lower() in names - said:
        cons.append(lambda v: v[me.lower()])      # the person typing is taken at their word
    if not cons or len(names) > 12:
        return None
    names = sorted(names)
    sols = []
    for bits in range(1 << len(names)):
        val = {n: bool(bits >> i & 1) for i, n in enumerate(names)}
        if all(c(val) for c in cons):
            sols.append(val)
            if len(sols) > 1:
                return None
    return {k.capitalize(): v for k, v in sols[0].items()} if sols else None


def pq(phrase, sol, me="Me"):
    """Answer a puzzle question or noun phrase, or None."""
    if not sol:
        return None
    s = tf(phrase).replace(" in the puzzle", "").replace(" here", "").replace(" there", "")
    m = re.fullmatch(r"(?:how many|count|the number of|number of)(?: the)?(?: of (them|.+?))?(?: people| persons)?(?: are| is)?(?: (?:all|both))? (t|f|ts|fs)(?: are| is)?", s)
    if m:
        want = m.group(2).startswith("t")
        grp = sol if m.group(1) in (None, "them") or m.group(1).startswith("the ") else [n.strip().capitalize() for n in re.split(r",\s*(?:and\s+)?|\s+and\s+", m.group(1))]
        if any(g not in sol for g in grp):
            return None
        return sum(sol[g] == want for g in grp)
    m = re.fullmatch(r"(?:the )?(?:name of )?(?:(?:who|whoever|which|the (?:only )?(?:one|person) who)(?: one| person)?(?: of them| of the \w+)?(?: is)?(?: the only one)?(?: the)?|the(?: only)?) (t|f)(?: one)?(?:'s name)?", s)
    if m:
        want = m.group(1) == "t"
        who = [n for n, t in sol.items() if t == want]
        return who[0] if len(who) == 1 else None
    m = re.fullmatch(r"(?:is|does|do|am) ([a-z]+) (?:really )?(t|f)", s)
    who = me if m and m.group(1) == "i" else m and m.group(1).capitalize()
    if who in sol:
        return "yes" if sol[who] == (m.group(2) == "t") else "no"
    return None


STORY = re.compile(r"(?:(?:after that|afterwards|later|then|next|meanwhile|finally)[,\s]+)?(?!(?:i|we|you|it|this|that|my|he|she|they|there|here)\b)"
                   r"[A-Za-z][a-z]+(?: and [A-Za-z][a-z]+)? (?:went|go|ran|moved|travelled|traveled|journeyed|walked|headed|got|took|grabbed|picked|dropped|"
                   r"discarded|put|left|gave|handed|passed|received|came|returned|\w+ed)\b(?: back| up| down)? (?:to|the|up|down|into|in|back)\b.*", re.I)


def story(s):
    s = s.strip()
    return not s.endswith("?") and bool(STORY.fullmatch(s.rstrip(".!")))


VALUE = re.compile(r"\d|\[|['\"‘“]|\b(?:it|its|that|them|those|their|my|me|i|mine|the (?:result|number|total|count|sum|word|name|list|value|date|output)|"
                   r"zero|one|two|three|four|five|six|seven|eight|nine|ten|"
                   r"jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\w*\b", re.I)


def bearing(cl, names=()):
    """Does a clause carry a value that the answer would depend on?"""
    low = cl.lower()
    low = re.sub(r"\b(?:two|both|one more|this|these|the following|following|that's all|it's|it is|let me|i'm|i am|i would|i'd|i have|i want|i need|i was|i got|i hope|is it|me this|for me|tell me|my (?:mom|dad|kids?|grandson|granddaughter|son|daughter|friend|boss|teacher|wife|husband|cousin|class|students|team))\b", " ", low)
    if VALUE.search(low):
        return True
    return any(re.search(r"\b" + re.escape(n.lower()) + r"\b", low) for n in names)


PAIR = re.compile(r"\[([-\d,\s]*)\]\s*(?:->|→|=>|⇒|:|\b(?:becomes|turns into|gives|maps to|goes to|yields|is turned into|is mapped to|produces|outputs|returns|became|turned into|gave)\b)\s*\[([-\d,\s]*)\]")
ASK = r"\W*(?:what|how|which|who|where|when|is|are|does|do|can|could|would|tell|count|take|start|begin|add|subtract|multiply|divide|write|spell|give|find|pick|choose|work|compute|calculate|use|apply|double|halve|square|reverse|say|let|please|i'?d like|i want|i need)\b"


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.?!])\s+|\n+", text) if s.strip()]


def context(s):
    """What kind of setup sentence this is, or None if it may be a request."""
    if story(s):
        return "story"
    if PAIR.search(s):
        return "demo"
    if s.rstrip().endswith("?") or re.match(ASK, s, re.I):
        return None
    if re.search(r"\b(?:t|f|ts|fs)\b", tf(s)):
        return "puzzle"
    if re.match(r"\W*(?:(?:actually|oh|also|and|so|well|okay|ok|anyway|these days|for work|for context|btw),?\s+)*(?:i|my|i'm|i've|i'd|i was|fave|favou?rite)\b", s, re.I):
        return "memory"
    return None


def cross(messages, state, text, flow, EVENT, FACTS, depth=0):
    """Answer a multi-skill request with the value grammar; None if any part is not understood."""
    import json
    users = [m.get("content") for m in messages if m.get("role") == "user" and isinstance(m.get("content"), str)]
    story_, demos = [], []
    for u in users:
        for s in sentences(u):
            if story(s):
                story_.append(re.sub(r"^\w", lambda c: c.group(0).upper(), s))
        demos += [(tuple(int(x) for x in re.findall(r"-?\d+", a)), tuple(int(x) for x in re.findall(r"-?\d+", b))) for a, b in PAIR.findall(u)]
    tool = None
    for m in reversed(messages):
        if m.get("role") == "tool":
            try:
                d = json.loads(m.get("content") or "{}")
                tool = d if isinstance(d, dict) else None
            except (ValueError, TypeError):
                pass
            break
    for m in reversed(messages):
        tc = m.get("tool_calls") or []
        if tc:
            state["last_tool"] = tc[0].get("function", {}).get("name", "")
            break
    # values from the previous user turn, so "it" can refer back across turns
    prev = []
    idx = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    if len(idx) > 1 and depth < 6:
        cross(messages[:idx[-2] + 1], {"facts": dict(state.get("facts", {}))}, users[-2], flow, EVENT, FACTS, depth + 1)
        prev = list(flow.LAST_VALUES)
    keep = [s for s in sentences(text) if not context(s)]
    if not keep:
        return None
    names = {w for s in story_ for w in re.findall(r"\b[A-Z][a-z]+\b", s)}
    try:
        flow.LAST_VALUES[:] = []
        return flow.run(" ".join(keep), state, story_, tool, demos or None, "\n".join(users), EVENT, FACTS, prev, names)
    except Exception:
        return None
