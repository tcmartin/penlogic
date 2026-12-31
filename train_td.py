"""Train on two-step tasks. The policy receives scalar terminal rewards only."""

from td_ops import action, kind, ACTIONS, episode, execute
from pathlib import Path
import json, random

PHRASES = {
    "vowels": "count vowels|number of vowels|tally the vowels",
    "consonants": "count consonants|number of consonants|tally consonants",
    "letters": "count letters|number of letters|length in letters",
    "reverse": "reverse it|write it backwards|reverse the order",
    "upper": "uppercase|all caps|use capital letters",
    "lower": "lowercase|small letters|lower case",
    "word": "spell it out|write it in words|convert to English words",
    "digitsum": "sum the digits|add the digits|digit sum",
    "double": "double it|twice that|multiply by two",
    "triple": "triple it|three times that|multiply by three",
    "square": "square it|raise to second power|squared",
    "parity": "even or odd|report parity|check parity",
    "sum": "sum the numbers|add them up|total them",
    "max": "maximum|largest value|highest number",
    "min": "minimum|smallest value|lowest number",
    "first": "first item|first value|initial entry",
    "last": "last item|last value|final entry",
    "add": "add|plus|increase by",
    "sub": "subtract|minus|decrease by",
    "mul": "multiply by|times|multiplied by",
}


def stream(seed, count):
    r = random.Random(seed)
    for _ in range(count):
        x = r.choice(
            [
                r.randint(2, 130),
                r.sample(range(1, 32), r.randint(3, 7)),
                r.choice(
                    [
                        "Marzipan",
                        "goose",
                        "Flamingo",
                        "Orchid",
                        "PEPPER",
                        "tromBone",
                        "Canyon",
                        "Nebraska",
                    ]
                ),
            ]
        )
        y = x
        instructions = []
        for _ in range(2):
            t = kind(y)
            if t == "int" and r.random() < 0.32:
                t = "argument"
            op = r.choice(ACTIONS[t])
            n = r.randint(2, 9) if t == "argument" else None
            instructions.append((r.choice(PHRASES[op].split("|")), n))
            y = action(y, op, n)
        yield x, instructions, y


def train(gamma=0.93, lam=0.85, count=24000):
    rng = random.Random(78)
    table = {}
    for i, (x, p, y) in enumerate(stream(234, count)):
        episode(
            table,
            x,
            p,
            y,
            rng,
            gamma=gamma,
            lam=lam,
            epsilon=0.35 - 0.25 * i / count,
            rate=0.15 - 0.11 * i / count,
        )
    return {k: {a: round(v, 4) for a, v in d.items()} for k, d in table.items()}


if __name__ == "__main__":
    for label, g, l in [("immediate", 0, 0), ("TD0", 0.93, 0), ("traces", 0.93, 0.85)]:
        t = train(g, l)
        good = 0
        for x, p, y in stream(411, 1000):
            clauses = [s + (f" {n}" if n else "") for s, n in p]
            good += execute(x, clauses, t, False)[0] == y
        print(label, good, "of 1000 in-template", flush=True)
        if label == "traces":
            Path("td_policy.json").write_text(
                json.dumps(t, sort_keys=True, separators=(",", ":")) + "\n"
            )
