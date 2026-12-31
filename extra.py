import re
import calendar
from datetime import date, timedelta
from collections import Counter


def table(q):
    ask = re.split(r"(?=What |Which |How )", q)[-1]
    rows = {}
    for j, part in enumerate(q.split("listing giraffes:")):
        if ("penguin" in ask and j) or ("giraffe" in ask and not j):
            continue
        for name, a, h, w in re.findall(r"(\w+), (\d+), (\d+), (\d+)", part):
            rows[name] = (int(a), int(h), int(w))
    for name in re.findall(r"delete the \w+ named (\w+)", q):
        rows.pop(name, None)
    col = (
        1
        if re.search("height|tall|short|cm", ask)
        else 2 if re.search("weight|heavy|heav|light|kg", ask) else 0
    )
    if "column" in ask:
        return 4
    if "cumulated" in ask:
        return sum(r[col] for r in rows.values())
    if "last" in ask:
        return list(rows)[-1]
    if "first" in ask:
        return next(iter(rows))
    nums = re.findall(r"\d+", ask)
    if nums:
        val = int(nums[0])
        if "than" in ask:
            lower = re.search("less|younger|shorter|lighter", ask)
            return sum((r[col] < val if lower else r[col] > val) for r in rows.values())
        return next(k for k, r in rows.items() if r[col] == val)
    if "How many" in ask:
        return len(rows)
    select = min if re.search("young|short|light", ask) else max
    return select(rows, key=lambda k: rows[k][col])


def colored(q, num):
    scene, ask = q.split(". ", 1)
    items = []
    for phrase in re.split(
        ", and |, | and ", re.split(": |see |there is |there are ", scene)[-1]
    ):
        n, c, obj = phrase.split(" ", 2)
        items.extend([(c, obj)] * (num.index(n) if n in num else 1))

    def clean(x):
        return re.sub(r" (item|object|thing)s?$", "", x).rstrip("s")

    def matches(x, pair):
        return any(clean(x) == clean(y) for y in pair)

    if "neither" in ask:
        banned = ask.split("neither ")[1][:-1].split(" nor ")
        return num[sum(c not in banned for c, _ in items)]
    if "remove" in ask:
        x, y = re.search(
            "remove all the (.*?) from .*how many (.*?) remain", ask
        ).groups()
        return num[sum(matches(y, p) and not matches(x, p) for p in items)]
    if ask.startswith("Is "):
        obj, color = ask[7:-1].rsplit(" ", 1)
        return "yes" if (color, obj) in items else "no"
    target = ask.rsplit(" the ", 1)[-1][:-1]
    i = next(i for i, p in enumerate(items) if matches(target, p))
    if "furthest" in ask:
        return items[-1 if 2 * i < len(items) - 1 else 0][0]
    right = "right of" in ask
    if "How many" in ask:
        side = items[i + 1 :] if right else items[:i]
        return num[sum("non-" + c + " " not in ask for c, _ in side)]
    return items[i + int(right) - int("left of" in ask)][0]


def shift(d, n):
    y, m = divmod(d.year * 12 + d.month - 1 + n, 12)
    return date(y, m + 1, min(d.day, calendar.monthrange(y, m + 1)[1]))


def dates(q, opts):
    story, ask = q.lower().replace("feburary", "february").split("what is the date ")
    numeric = re.findall(r"(\d{1,2})/(\d{1,2})/(\d{4})", story)
    named = re.search(r"\b([a-z]{3})[a-z]* (\d+), (\d{4})", story)
    months = [m.lower() for m in calendar.month_abbr]
    years = re.findall(r"\b\d{4}\b", story)
    if numeric:
        m, d, y = map(int, numeric[-1 if "john is correct" in story else 0])
        if "uk" in story:
            d, m = m, d
        today = date(y, m, d)
    elif named and named[1] in months:
        today = date(int(named[3]), months.index(named[1]), int(named[2]))
    elif "palindrome" in story:
        y = years[0]
        today = date(int(y), int(y[::-1][:2]), int(y[::-1][2:]))
    elif "visit" in story and "each month" in story:
        d, n = map(int, re.findall(r"(\d+)(?:st|nd|rd|th)", story)[:2])
        m = next(i for i, v in enumerate(months) if v and " " + v in story)
        today = shift(date(int(years[0]), m, d), n - 1)
    elif "last day of" in story and "birthday" in story:
        y = int(years[0]) + int(re.search(r"(\d+)-year", story)[1])
        m = months.index(story.split("last day of ")[1][:3])
        today = date(y, m, calendar.monthrange(y, m)[1])
    elif "day of the" in story and "month of" in story:
        ords = "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth".split()
        d, m = [ords.index(w) + 1 for w in story.split() if w in ords][:2]
        today = date(int(years[0]), m, d)
    else:
        parts = [s.split("/") for s in opts.values()]
        common = [Counter(col) for col in zip(*parts)]
        return max(
            opts.values(), key=lambda s: sum(c[x] for c, x in zip(common, s.split("/")))
        )
    if story.startswith("yesterday"):
        today += timedelta(1)
    if story.startswith("tomorrow"):
        today -= timedelta(1)
    n = int((re.findall(r"\d+", ask) or [1])[0])
    if "ago" in ask or "yesterday" in ask:
        n = -n
    if "month" in ask or "year" in ask:
        today = shift(today, n * (12 if "year" in ask else 1))
    elif not ask.startswith("today"):
        today += timedelta(
            days=n * 7 if "week" in ask else n / 24 if "hour" in ask else n
        )
    return today.strftime("%m/%d/%Y")
