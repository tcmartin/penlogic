"""Dialogue state for conversations with tool results (outside the 90,000-byte core; own budget line).

chat.cross asks this module first. It rewrites the conversation into one the core grammar can answer:
* the last derivation is kept as (question, record): a follow-up that changes one input ("2 extra hours",
  "two days late", "return the bread", "if the last transaction hadn't happened", "add 4 to every time")
  changes the record and asks the earlier question again;
* "them", "those two", "both", "the two answers" become the last two numbers answered;
* two tool results of the same shape are records of one table: "which is cheaper / warmer / who scored more",
  each record's value is its fields combined ("per"-fields times the given count, lists summed), the answer is
  the record's name, and "by how much" is the gap;
* an answer that names a record keeps it in focus: "that one", "that player", "the colder city" read its fields.
Returns None when nothing applies, and the core answers (or refuses) as usual.
"""
import copy, json, re

W = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "ten": 10}
LOW = r"cheaper|cheapest|colder|coldest|less|least|fewer|lower|lowest|shorter"
CMP = LOW + r"|warmer|warmest|more|most|higher|highest|bigger|longer|dearer|pricier"


def num(w):
    return int(w) if re.fullmatch(r"\d+", w) else W.get(w.lower())


def nums(t):
    return [float(x) if "." in x else int(x) for x in re.findall(r"-?\d+(?:\.\d+)?", t or "")]


def leaves(d, pre=()):
    for k, v in d.items():
        yield from leaves(v, pre + (k,)) if isinstance(v, dict) else [(pre + (k,), v)]


def field(d, word):
    """The leaf whose key shares the word's stem (numbers or lists)."""
    s = word.lower()[:4]
    ps = [p for p, v in leaves(d) if s in p[-1].lower() and isinstance(v, (int, float, list))]
    return next((p for p in ps if p[-1].lower().startswith(s)), ps[0] if ps else None)


def put(d, p, v):
    for k in p[:-1]:
        d = d[k]
    d[p[-1]] = v


def get(d, p):
    for k in p:
        d = d[k]
    return d


def change(recs, text):
    """Apply a what-if to the records; True if something changed."""
    t = text.lower()
    for d in recs:
        m = re.search(r"\b(\d+|an?|one|two|three|four|five) (?:extra|more|additional) (\w+)", t) or re.search(r"\b(\d+|an?|one|two|three) (\w+) (late|later|longer|early|earlier|shorter)\b", t)
        if m and field(d, m.group(2)) and num(m.group(1)):
            p = field(d, m.group(2))
            put(d, p, get(d, p) + num(m.group(1)) * (-1 if m.lastindex == 3 and m.group(3) in ("early", "earlier", "shorter") else 1))
            return True
        m = re.search(r"\badd (\d+) (?:\w+ )?to (?:every|each|all)", t)
        lists = [(p, v) for p, v in leaves(d) if isinstance(v, list) and v and all(isinstance(x, (int, float)) for x in v)]
        if m and lists:
            put(d, lists[0][0], [x + int(m.group(1)) for x in lists[0][1]])
            return True
        m = re.search(r"\blast (\w+?)s? (?:had ?n.t|hadn't|had not|didn't|did not) happen|\bwithout the last (\w+?)s?\b", t)
        if m:
            p = field(d, m.group(1) or m.group(2))
            if p and isinstance(get(d, p), list):
                put(d, p, get(d, p)[:-1])
                return True
        m = re.search(r"\b(?:return|drop|remove|skip|without) the (\w+)", t)
        for p, v in leaves(d):
            if m and isinstance(v, list) and all(isinstance(x, dict) for x in v) and any(m.group(1) in map(str, x.values()) for x in v):
                put(d, p, [x for x in v if m.group(1) not in map(str, x.values())])
                return True
    return False


def value(d, t):
    """A record's value for a comparison: numbers, with "per" fields times the count in the question."""
    n = next((num(x) for x in re.findall(r"\bfor (\d+|two|three|four|five) \w+", t)), None)
    vs = [(p[-1], v) for p, v in leaves(d) if isinstance(v, (int, float)) or isinstance(v, list) and v and all(isinstance(x, (int, float)) for x in v)]
    if len(vs) == 1:
        v = vs[0][1]
        return sum(v) if isinstance(v, list) else v
    if n:
        return sum(v * n if re.search(r"per|daily|day|rate", k) else v for k, v in vs if not isinstance(v, list))
    return None


def name(d):
    return next((v for p, v in leaves(d) if isinstance(v, str) and not re.fullmatch(r"[\d:\-]+", v)), None)


def handle(messages, state, ask):
    """ask(messages, text) runs the core on a conversation. Returns an answer or None."""
    tools = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    users = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    if not tools or not users:
        return None
    text = messages[users[-1]].get("content") or ""
    said = [m.get("content") or "" for m in messages if m.get("role") == "assistant"]
    recs = []
    for i in tools:
        try:
            recs.append(json.loads(messages[i]["content"]))
        except (ValueError, TypeError):
            return None
    qs = [j for j in users[:-1] if "?" in (messages[j].get("content") or "")]
    # 1. "them", "those two", "both": the last two numbers answered
    two = [x for s in said[-2:] for x in nums(s)[-1:]]
    if len(two) == 2 and re.search(r"\b(?:them|those(?: two)?(?: \w+)?|both(?: of them)?|the two(?: \w+)?)\b", text, re.I):
        t = re.sub(r"\b(?:them|those(?: two)?(?: \w+s)?|both(?: of them)?|the two(?: \w+s)?)\b", f"{two[0]} and {two[1]}", text, count=1, flags=re.I)
        return ask(messages, t)
    # 2. a what-if on the last derivation: change the record, ask the earlier question again
    new = copy.deepcopy(recs)
    if qs and len(users) > 1 and re.search(r"\bwhat if\b|\binstead\b|\bnow\b|\bif i\b", text, re.I) and change(new, text):
        m2 = [dict(m) for m in messages[:qs[0] + 1]]
        for i, d in zip(tools, new):
            if i < len(m2):
                m2[i]["content"] = json.dumps(d)
        before = [m.get("content") or "" for m in messages[qs[0] + 1:] if m.get("role") == "assistant"][:1]
        got = ask(m2, m2[-1]["content"])
        # the changed input must change the answer, or the earlier reading did not use it: not understood
        return got if got and before and nums(got)[-1:] != nums(before[0])[-1:] else None
    # 3. two records of one shape: compare them
    if len(recs) == 2 and set(recs[0]) == set(recs[1]):
        asked = " ".join(messages[j].get("content") or "" for j in users)
        cq = next((messages[j]["content"] for j in users if re.search(r"\b(?:" + CMP + r")\b", messages[j].get("content") or "", re.I)), None)
        if cq:
            vals = [value(d, cq.lower()) for d in recs]
            if None not in vals and vals[0] != vals[1]:
                lo = re.search(r"\b(?:" + LOW + r")\b", cq, re.I)
                k = vals.index(min(vals) if lo else max(vals))
                if text is cq or messages[users[-1]]["content"] == cq:
                    return f"{name(recs[k])}."
                if re.search(r"\bby how (?:much|many)\b|\bgap\b|\bdifference\b", text, re.I):
                    return f"{abs(vals[0] - vals[1]):g}."
                other = re.search(r"\b(?:" + CMP + r")\b", text, re.I)
                focus = recs[1 - k] if other and bool(re.search(LOW, other.group(0))) != bool(lo) else recs[k]
                ref = r"\b(?:that (?:one|player|person|city|company|place|item)|the (?:" + CMP + r") (?:one|city|player|item))"
                if re.search(ref, text, re.I):
                    one = [v for p, v in leaves(focus) if isinstance(v, (int, float))]
                    t = re.sub(r"\b(\w+) of " + ref[2:], lambda m: f"{m.group(1)} times {one[0]}", text, flags=re.I) if len(one) == 1 else text
                    t = re.sub(ref + r"('s)?", lambda m: name(focus) + (m.group(1) or ""), t, flags=re.I)
                    return ask([{"role": "tool", "content": json.dumps(focus)}, {"role": "user", "content": t}], t)
    return None


# --- record calculator: value search over tool records, asked when the core refuses
COUNT = r"qty|quantity|items?|count|hours?|days?|nights?|visits?|sessions?|weeks?|months?|kg|litres?|people|adults?|kids?|tickets?|units?|reps|sets|walks|pizzas|beds|boxes"
iscount = lambda ws: any(re.fullmatch(COUNT, w) for w in ws) and not set(ws) & {"per", "each", "rate", "price", "fee", "cost"}
MAXW = "most highest largest biggest longest heaviest warmest hottest best top greatest more higher larger bigger longer heavier warmer hotter pricier dearer costlier".split()
MINW = "least lowest smallest shortest lightest coldest coolest cheapest fewest less lower smaller shorter lighter colder cooler cheaper".split()
CUE = {"sum": "total altogether combined sum all whole overall together spend spent", "diff": "difference gap more than less left remaining after minus rise change between apart",
       "mul": "times cost costs owe pay bill price charge each per for total", "div": "per each average split how days",
       "date": "when date day weekday arrive arrives due end ends leave return"}


def words(s):
    return [w for w in re.findall(r"[a-z]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", s).lower()) if len(w) > 1]


def near_of(w):
    from pipeline import neighbors
    return {w[:4]} | {x[:4] for x in neighbors().get(w, [])[:8]}


def near(w, lits, q):
    """A word that names a number given in the question ("an income of 2400")."""
    return any(re.search(r"\b" + w + r"\b(?: \w+){0,2} (?:of )?" + re.escape(str(x)) + r"\b|\b" + re.escape(str(x)) + r" " + w, q) for x in lits)


def calc(recs, question, prev=None):
    """Typed compositions of record fields; the one that explains every content word of the question."""
    import spot
    from datetime import date, timedelta
    q = question.lower()
    lits = [float(x) if "." in x else int(x) for x in re.findall(r"(?<![\w-])\d+(?:\.\d+)?(?![\w-])", q)]
    stop = spot.ENDBAN | spot.QW | spot.CONN | spot.TOOLQ | {"much", "many", "what", "whats", "that", "this", "get", "tell", "give", "please"}
    content = [w for w in re.findall(r"[a-z]+", q) if w not in stop and (w not in (spot.IGNORE or ()) or w in CUE["sum"] + CUE["diff"]) and len(w) > 2]
    nums, cols, names, dates = [], [], [], []
    for d in recs:
        for p, v in leaves(d):
            ws = [w for k in p for w in words(k)]
            if isinstance(v, bool):
                continue
            if isinstance(v, (int, float)):
                nums.append((v, ws, d))
            elif isinstance(v, list) and v and all(isinstance(x, (int, float)) for x in v):
                cols.append((v, ws, d))
            elif isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
                for c in v[0]:
                    col = [x.get(c) for x in v]
                    if all(isinstance(x, (int, float)) for x in col):
                        cols.append((col, ws + words(c), d))
                    elif all(isinstance(x, str) for x in col):
                        names.append((col, ws + words(c), d))
            elif isinstance(v, str) and re.fullmatch(r"\d{4}-\d\d-\d\d", v):
                dates.append((date(*map(int, v.split("-"))), ws, d))
        sub = [(k, v) for k, v in d.items() if isinstance(v, dict) and v and all(isinstance(x, (int, float)) for x in v.values())]
        for k, v in sub:
            cols.append((list(v.values()), words(k), d))
            names.append((list(v.keys()), words(k), d))
    if prev is not None and isinstance(prev, (int, float)):
        nums.append((prev, ["that", "it", "result"], None))
    cands = []

    def add(v, ws, t, cue="", lit=0, k=1):
        cands.append((v, set(ws), set(cue.split()), t, lit, k))
    for v, ws, d in nums:
        add(v, ws, "n")
        for x in lits:
            u = re.search(rf"\b{x} (\w+)", q)
            if u and u.group(1) not in spot.NOISE and not any(u.group(1)[:3] == w[:3] for w in ws):
                continue
            add(v * x, ws, "n", CUE["mul"], 1)
            add(v + x, ws, "n", "plus more add extra", 1)
            add(x - v, ws, "n", CUE["diff"], 1)
            if v and x % v == 0 or v and x > v:
                add(x / v, ws, "n", CUE["div"], 1)
    for (a, wa, da), (b, wb, db) in ((x, y) for x in nums for y in nums if x is not y):
        if iscount(wa) or iscount(wb):
            add(a * b, wa + wb, "n", CUE["mul"], 0, 2)
        add(a + b, wa + wb, "n", CUE["sum"], 0, 2)
        add(abs(a - b), wa + wb, "n", CUE["diff"], 0, 2)
    for c, ws, d in cols:
        add(sum(c), ws, "n", CUE["sum"])
        add(max(c), ws, "n", " ".join(MAXW))
        add(min(c), ws, "n", " ".join(MINW))
        add(max(c) - min(c), ws, "n", CUE["diff"] + " most least highest lowest warmest coldest")
        add(len(c), ws, "n", "how many number count")
        for x in lits:
            add(x - sum(c), ws, "n", CUE["diff"] + " all them", 1)
            if sum(c) % x == 0:
                add(sum(c) // x, ws, "n", CUE["div"] + " all them", 1)
        for v, wv, dv in nums:
            if dv is d:
                add(v + sum(c), ws + wv, "n", "end final balance after", 0, 2)
        for nm, wn, dn in names:
            if dn is d and len(nm) == len(c):
                add(nm[c.index(max(c))], ws + wn, "w", " ".join(MAXW))
                add(nm[c.index(min(c))], ws + wn, "w", " ".join(MINW))
    for dt, ws, d in dates:
        for v, wv, dv in nums:
            if dv is d:
                for late in [0] + lits:
                    add(dt + timedelta(v + late), ws + wv, "d", CUE["date"] + (" late later" if late else ""), bool(late))
        for dt2, ws2, d2 in dates:
            if dt2 > dt:
                add((dt2 - dt).days, ws + ws2, "n", "days nights long how many between from")
    if len(recs) == 2 and all(set(r) == set(recs[0]) for r in recs):
        per = []
        for d in recs:
            ns = [(v, ws) for v, ws, dd in nums if dd is d]
            per.append(ns)
        nm = [next((v for p, v in leaves(d) if isinstance(v, str)), None) for d in recs]
        for i in range(len(per[0])):
            for j in range(i, len(per[0])):
                for lit, plus in [(x, y) for x in [None] + lits for y in (0, 1)]:
                    if plus and (i == j or not lit):
                        continue
                    if not plus and i != j and not (iscount(per[0][i][1]) or iscount(per[0][j][1])):
                        continue  # a product needs a count: price times price is not a quantity
                    u = re.search(rf"\b{lit} (\w+)", q) if lit else None
                    if u and not any(u.group(1)[:3] == w[:3] for w in per[0][i][1]):
                        continue  # "for 3 days" multiplies the field measured in days
                    vals = [r[i][0] * lit + r[j][0] if plus else r[i][0] * (r[j][0] if j != i else 1) * (lit or 1) for r in per]
                    ws = per[0][i][1] + (per[0][j][1] if j != i else [])
                    if vals[0] != vals[1] and None not in nm:
                        k = 1 + (j != i)
                        add(nm[vals.index(max(vals))], ws, "w", " ".join(MAXW) + " which who", bool(lit), k)
                        add(nm[vals.index(min(vals))], ws, "w", " ".join(MINW) + " which who", bool(lit), k)
                        add(abs(vals[0] - vals[1]), ws, "n", CUE["diff"] + " much many save saving", bool(lit), k)
    want = "w" if re.search(r"(?:^|[,.;:]\s*)\W*(?:which|who)\b", q) else "d" if re.search(r"\b(?:when|what (?:date|day)|which day|weekday)\b", q) else "n"
    best, top = [], -1
    for v, ws, cue, t, lit, k in cands:
        if t != want or lits and not lit:
            continue  # wrong kind of answer, or a number given in the question left unused
        stems, cues = {w[:4] for w in ws}, {w[:5] for w in cue}
        ok = [w for w in content if any(w[:4].startswith(x) for x in stems) or w[:5] in cues or near_of(w) & stems or near(w, lits, q)]
        score = len(ok) * 10 + k  # explained words first, then the composition that uses more of the record
        if len(ok) < len(content):
            continue
        if score > top:
            best, top = [v], score
        elif score == top and v not in best:
            best.append(v)
    if len(best) != 1:
        return None
    v = best[0]
    import flow
    return flow.show(flow.clean(v)) + "." if not isinstance(v, date) else flow.show(v) + "."
