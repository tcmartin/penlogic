"""Small event interpreter. The only inputs at inference are the story and question."""

import re
from collections import defaultdict
from functools import lru_cache

CLOCK = {
    "yesterday": 0,
    "this morning": 1,
    "this afternoon": 2,
    "this evening": 3,
    "tonight": 4,
    "tomorrow": 5,
}
PRONOUNS = {"he", "she", "they", "him", "her", "them"}
NUM = "none one two three four five six seven eight nine ten".split()


@lru_cache(maxsize=30000)
def parse(line):
    text = line.lower().strip(" .")
    stamp = -1
    for key, value in CLOCK.items():
        if re.search(r"\b" + key + r"\b", text):
            stamp = value
            text = text.replace(key, "")
    text = re.sub(
        r"^(?:(?:after that|afterwards|then|later|following that|next|subsequently|before that|and then|finally)[, ]+)+",
        "",
        text.strip(" ,"),
    )
    words = re.findall("[a-z]+", text)
    if len(words) < 3:
        return stamp, (), "", ()
    agents = [words.pop(0)]
    while len(words) > 2 and words[0] == "and":
        words.pop(0)
        agents.append(words.pop(0))
    verb = words.pop(0)
    args = tuple(
        w
        for w in words
        if w
        not in (
            "the",
            "a",
            "an",
            "there",
            "up",
            "down",
            "back",
            "to",
            "in",
            "into",
            "at",
            "or",
        )
    )
    return stamp, tuple(agents), verb, args


def answer(lines, question, rules, *, coref=True, groups=True, clock=True):
    previous = ()
    events = []
    for line in lines:
        stamp, subjects, verb, args = parse(line)
        if not subjects or not args:
            continue
        if coref and subjects[0] in PRONOUNS:
            subjects = previous
        if not groups:
            subjects = subjects[:1]
        previous = subjects
        events.append((stamp, subjects, verb, args))
    if clock:
        events.sort(key=lambda e: e[0])
    history = defaultdict(list)
    bags = defaultdict(dict)
    unsure = {}

    def move(x, loc):
        unsure.pop(x, None)
        if not history[x] or history[x][-1] != loc:
            history[x].append(loc)

    for _, subjects, verb, args in events:
        obj = args[-1]
        for who in subjects:
            action = rules.get(verb)
            if verb == "is" and "either" in args:
                unsure[who] = set(args[1:])
            elif verb == "is" and ("not" in args or "no" in args):
                unsure[who] = set()
            elif action == "move" or verb == "is":
                move(who, obj)
                for item in bags[who]:
                    move(item, obj)
            elif action == "give" and len(args) == 2:
                bags[who].pop(args[0], None)
                bags[args[1]][args[0]] = True
            elif action == "take":
                bags[who][obj] = True
                if history[who]:
                    move(obj, history[who][-1])
            elif action == "drop":
                bags[who].pop(obj, None)
    q = [
        w for w in re.findall("[a-z]+", question.lower()) if w not in ("the", "a", "an")
    ]
    if not q:
        return ""
    if "before" in q:
        route = history[q[q.index("before") - 1]]
        return next(
            (a for a, b in reversed(list(zip(route, route[1:]))) if b == q[-1]), ""
        )
    if q[0] == "where":
        return (history[q[-1]] or [""])[-1]
    if q[0] == "is":
        if q[1] in unsure:
            return "maybe" if q[-1] in unsure[q[1]] else "no"
        return "yes" if history[q[1]][-1:] == [q[-1]] else "no"
    if "carrying" in q:
        bag = bags[q[-2]]
        if "many" in q:
            return NUM[len(bag)] if len(bag) < len(NUM) else str(len(bag))
        return ",".join(bag) or "nothing"
    return ""
