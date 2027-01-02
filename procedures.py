"""Learn small named programs from explicit demonstrations. Only fixed operators can run."""

from functools import lru_cache
import json, re
from pathlib import Path

NAME = r"[a-z][a-z0-9 _-]{0,39}"
TEACH = re.compile(rf"(?i)(?:/teach |teach )({NAME}): *(.+)")
APPLY = re.compile(r"(?i)(?:/apply |apply )([^:]{1,240}): *(.{1,240})")
AGAIN = re.compile(r"(?i)(?:again|and for|what about)[: ]+(.{1,240}?)\??")
OP = {
    "reverse": lambda s: s[::-1],
    "upper": str.upper,
    "lower": str.lower,
    "title": str.title,
    "sort": lambda s: " ".join(sorted(s.split())),
    "reverse words": lambda s: " ".join(s.split()[::-1]),
    "initials": lambda s: "".join(t[0] for t in s.split()),
    "first": lambda s: s.split()[0],
    "last": lambda s: s.split()[-1],
    "join": lambda s: "".join(s.split()),
    "hyphenate": lambda s: "-".join(s.split()),
    "length": lambda s: str(len(s)),
    "count words": lambda s: str(len(s.split())),
    "digits": lambda s: "".join(c for c in s if c.isdigit()),
    "letters": lambda s: "".join(c for c in s if c.isalpha()),
}


def integer(x):
    return bool(re.fullmatch(r"-?[0-9]{1,12}", x))


def numeric(x):
    yield "x", x
    yield "x²", x * x
    yield "abs(x)", abs(x)
    for k in range(2, 21):
        yield f"x mod {k}", x % k
        yield f"x // {k}", x // k


def run(rule, x):
    if rule[0] == "number":
        if integer(x):
            _, key, a, b = rule
            return str(a * dict(numeric(int(x)))[key] + b)
    else:
        _, ops, prefix, suffix = rule
        for op in ops:
            if not x.strip():
                return
            x = OP[op](x)
        value = prefix + x + suffix
        if len(value) <= 240:
            return value


@lru_cache(512)
def fit(pairs):
    if len(pairs) < 2:
        return
    if all(integer(x) and integer(y) for x, y in pairs):
        vals = [(dict(numeric(int(x))), int(y)) for x, y in pairs]
        base, y0 = vals[0]
        for key, v in base.items():
            for row, y in vals[1:]:
                if row[key] == v:
                    continue
                a, rem = divmod(y - y0, row[key] - v)
                if rem:
                    break
                rule = ("number", key, a, y0 - a * v)
                if all(run(rule, x) == out for x, out in pairs):
                    return rule
                break
    # Prefer short descriptions, allowing constant wrappers such as an invoice prefix.
    paths = [()] + [(a,) for a in OP] + [(a, b) for a in OP for b in OP if a != b]
    x, y = pairs[0]
    best = None
    for ops in paths:
        mid = run(("text", ops, "", ""), x)
        if not mid or mid not in y:
            continue
        for j in range(len(y) - len(mid) + 1):
            if not y.startswith(mid, j):
                continue
            rule = ("text", ops, y[:j], y[j + len(mid) :])
            cost = 2 * len(ops) + len(y) - len(mid)
            if best and cost >= best[0]:
                continue
            if all(run(rule, a) == b for a, b in pairs):
                best = (cost, rule)
    return best and best[1]


def update(previous, body):
    examples = dict(previous)
    for line in body.split(";"):
        pair = [s.strip() for s in line.split("->")]
        if len(pair) != 2 or not all(0 < len(s) <= 240 for s in pair):
            return
        x, y = pair
        if examples.get(x, y) != y:
            return
        examples[x] = y
    if len(examples) > 48:
        return
    pairs = tuple(examples.items())
    if len(pairs) > 1 and not fit(pairs):
        return
    return pairs


def events(messages):
    for m in messages:
        t = m.get("content")
        if m.get("role") == "user" and isinstance(t, str):
            yield t.strip()


def process(messages):
    text = messages[-1].get("content")
    if messages[-1].get("role") != "user" or not isinstance(text, str):
        return
    text = text.strip()
    teach = TEACH.fullmatch(text)
    apply = APPLY.fullmatch(text)
    again = AGAIN.fullmatch(text)
    if not (teach or apply or again or text == "/skills"):
        return
    book = {}
    last = None
    for t in events(messages[:-1]):
        lesson = TEACH.fullmatch(t)
        if lesson:
            name = lesson[1].lower().strip()
            result = update(book.get(name, ()), lesson[2])
            if result:
                book[name] = result
            last = None
        elif APPLY.fullmatch(t):
            last = APPLY.fullmatch(t)[1]
        elif not AGAIN.fullmatch(t):
            last = None
    if teach:
        name = teach[1].lower().strip()
        pairs = update(book.get(name, ()), teach[2])
        if not pairs:
            return (
                "I couldn't fit those examples together. I kept the previous version."
            )
        if len(pairs) == 1:
            return f"I saved one example for {name}. Give me another to learn the rule."
        return f"I learned {name} from {len(pairs)} examples."
    if text == "/skills":
        return ", ".join(sorted(book)) or "No procedures learned yet."
    if again and not last:
        return
    path, value = apply.groups() if apply else (last, again[1])
    if path.startswith("?"):
        from weight_space import lesson

        chosen = lesson(
            [*messages[:-1], dict(role="user", content="Classify: " + path[1:].strip())]
        )
        if not chosen or chosen.lower() not in book:
            return "I could not select a learned procedure for that cue."
        path = chosen
    names = [name.strip().lower() for name in path.split("|")]
    if not 1 <= len(names) <= 6:
        return "Use one to six named steps."
    for name in names:
        if name not in book:
            return f"I haven't learned {name}."
        pairs = book[name]
        rule = fit(pairs)
        value = dict(pairs).get(value) or (run(rule, value) if rule else None)
        if not value:
            return f"I need more examples for {name}."
    return value


def load(path):
    if not path or not Path(path).exists():
        return []
    with Path(path).open() as f:
        return [dict(role="user", content=json.loads(line)) for line in f]


def save(path, text, answer):
    if not path:
        return
    if (
        TEACH.fullmatch(text)
        and answer
        and answer.startswith(("I learned ", "I saved "))
        or text.lower().startswith(("learn labels:", "add labels:", "rules:", "links:"))
    ):
        with Path(path).open("a") as f:
            f.write(json.dumps(text) + "\n")
