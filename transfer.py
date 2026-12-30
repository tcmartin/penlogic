"""Follow-up experiment. Keep the original solver frozen."""

import random
import re
import sys
from pathlib import Path
from replay import inputs, predict, normalized


def track(text):
    story, _, choices = text.partition("Options:")
    options = dict(re.findall(r"^([(][A-Z][)]) (.+)$", choices, re.M))
    # Infer ownership by matching option text in the initial assignments.
    clauses = re.split(r"\.\s+|\n", story.strip())
    owners = {}
    for clause in clauses:
        if ": " not in clause:
            continue
        for part in re.split(r", (?:and )?", clause.rsplit(": ", 1)[1]):
            name = part.split()[0]
            hits = [
                k
                for k, v in options.items()
                if re.search(r"\b" + re.escape(v) + r"$", part, re.I)
            ]
            if hits:
                owners[name] = max(hits, key=lambda k: len(options[k]))
    if len(owners) != len(options) or len(owners) < 2:
        return ""
    names = r"\b(?:" + "|".join(map(re.escape, owners)) + r")\b"
    for clause in clauses:
        if re.search(
            r"\b(?:trade|swap|switch|exchange|swapped|traded|exchanged)\b", clause
        ):
            pair = re.findall(names, clause)
            if len(pair) == 2:
                a, b = pair
                owners[a], owners[b] = owners[b], owners[a]
    query = re.findall(names, clauses[-1])
    return owners[query[0]] if len(query) == 1 else ""


def synthetic(rng, n):
    names = rng.sample(
        "Lila Omar Inez Kai Rosa Dale Tia Paul Finn Bao Mira Joy".split(), n
    )
    items = rng.sample(
        "kite drum bell hat cup book mug ball flag pen lamp ring".split(), n
    )
    options = rng.sample(items, n)
    story = [
        "Initial items: " + ", ".join(f"{s} has a {t}" for s, t in zip(names, items))
    ]
    swaps = [rng.sample(names, 2) for _ in range(rng.randint(1, 30))]
    for a, b in swaps:
        story.append(f"{a} and {b} {rng.choice(['exchange','trade','swap'])} items")
    who = rng.choice(names)
    story.append(f"What does {who} own?")
    # Compute ground truth independently by tracing the requested item backwards.
    for a, b in reversed(swaps):
        who = {a: b, b: a}.get(who, who)
    letter = lambda i: f"({chr(65+i)})"
    prompt = (
        ". ".join(story)
        + "\nOptions:\n"
        + "\n".join(f"{letter(i)} {o}" for i, o in enumerate(options))
    )
    return prompt, letter(options.index(items[names.index(who)]))


if __name__ == "__main__":
    rows = [
        (q, y)
        for t, i, q, y in inputs(Path(sys.argv[1]))
        if t.startswith("tracking_shuffled")
    ]
    if len(rows) != 120:
        raise ValueError("Expected 120 swap questions")
    rng = random.Random(3112)
    for label, data in [
        ("original", rows),
        (
            "renamed",
            [(q.replace("Alice", "Zora").replace("Bob", "Niko"), y) for q, y in rows],
        ),
        ("generated", [synthetic(rng, rng.randint(3, 12)) for _ in range(1000)]),
    ]:
        print(
            label,
            len(data),
            *[
                sum(normalized(f(q)) == normalized(y) for q, y in data)
                for f in (predict, track)
            ],
        )
