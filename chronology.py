"""Convert a cited pair of full dates into checkable calendar comparisons."""

import re
from datetime import datetime
from reference import lookup, cite, last_source
from reader import sentences

DATE = r"(?:\d{1,2} [A-Za-z]+ \d{4}|[A-Za-z]+ \d{1,2}, \d{4})"
LIFE = re.compile(r"\([^()]{0,75}?(" + DATE + r")\s*[–—-]\s*(" + DATE + r")\)")


def parse(text):
    return datetime.strptime(text, "%B %d, %Y" if "," in text else "%d %B %Y").date()


def life(name):
    name = name.strip(" .,?!")
    if not re.fullmatch(r"[\w .’'-]{2,80}", name):
        return
    for title, body in lookup(name, name):
        m = LIFE.search(body[:500])
        if not m:
            return
        try:
            a, b = map(parse, m.groups())
        except ValueError:
            return
        if not 0 < (b - a).days < 130 * 366:
            return
        return title, a, b


def age(a, b):
    return b.year - a.year - ((b.month, b.day) < (a.month, a.day))


def compare(messages, text):
    m = re.fullmatch(
        r"(?i)who (was born (?:first|earlier|later)|died (?:first|earlier|later)|lived longer|was older)[:,]? +(.{2,80}?) *(?:, | or | and )(.{2,80})",
        text,
    )
    if m:
        kind = m[1].lower()
        left, right = life(m[2]), life(m[3])
        if not left or not right:
            return

        def metric(row):
            t, start, end = row
            if kind == "lived longer":
                return (end - start).days
            return (end if kind.startswith("died") else start).toordinal() * (
                1 if "later" in kind else -1
            )

        if metric(left) == metric(right):
            return
        who = max((left, right), key=metric)[0]
        lines = [who + "."]
        for title, a, b in (left, right):
            lines.append(
                f"{title} ({a:%d %b %Y} – {b:%d %b %Y}) lived {age(a,b)} years. "
                + cite(title)
            )
        return "\n\n".join(lines)
    m = re.fullmatch(
        r"(?i)how old was (.{2,80}?) (?:at (?:the time of )?(?:(?:his|her|their) )?death|when (?:he|she|they) died)\??",
        text,
    )
    if m:
        name = last_source(messages) if m[1].lower() in ("he", "she", "they") else m[1]
        data = life(name) if name else None
        if data:
            t, a, b = data
            return (
                f"{t} died at {age(a,b)}. Born {a:%d %B %Y}, died {b:%d %B %Y}.\n\n"
                + cite(t)
            )
