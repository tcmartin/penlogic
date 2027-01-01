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
