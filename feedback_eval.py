from adaptive import Learner, predict
from list_eval import TEST, examples
from pathlib import Path
from collections import Counter
import random, sys, json


def measure(stream):
    summary = Counter()
    for key, rows in stream:
        models = [Learner(False), Learner(True)]
        for x, y in rows[:2]:
            for m in models:
                m.observe(x, y)
        frozen = models[0].model
        frozen_loop = models[1].model
        for x, y in rows[2:8]:
            for m in models:
                n = "loops" if m.extended else "lists"
                summary[n + "_online"] += predict(m.model, x) == y
                summary[n + "_changed"] += m.observe(x, y)
            summary["frozen_online"] += predict(frozen, x) == y
            summary["frozen_loop_online"] += predict(frozen_loop, x) == y
        for name, p in zip(
            ["frozen", "frozen_loop", "lists", "loops"],
            [frozen, frozen_loop] + [m.model for m in models],
        ):
            hits = sum(predict(p, x) == y for x, y in rows[8:])
            summary[name + "_perfect"] += hits == len(rows) - 8
            summary[name + "_correct"] += hits
            summary[name + "_unsupported"] += p is None
            if p:
                summary[name + "_prior_errors"] += sum(
                    predict(p, x) != y for x, y in rows[:8]
                )
        summary["tasks"] += 1
        summary["queries"] += len(rows) - 8
    return dict(summary)


def generators():
    rng = random.Random(38901)
    # First two demonstrations are short enough to leave the recurrence ambiguous.
    seen = set()
    while len(seen) < 60:
        a, b, c, d = [rng.choice([-2, -1, 0, 1, 2]) for _ in range(4)]
        if not b or (a, b, c, d) in seen:
            continue
        seen.add((a, b, c, d))
        rows = []
        for j in range(32):
            length = 1 if j < 2 else rng.randint(3, 7) if j < 8 else rng.randint(14, 30)
            x = tuple(rng.sample(range(50), length))
            while any(prev == x for prev, y in rows):
                x = tuple(rng.sample(range(50), length))
            y = []
            for i, v in enumerate(x):
                y.append(a * v + b * (y[-1] if y else 0) + c * i + d)
            rows.append((x, tuple(y)))
        yield len(seen), rows


if __name__ == "__main__":
    print(
        "List Functions",
        json.dumps(measure((i, examples(Path(sys.argv[1]), i)) for i in TEST)),
        flush=True,
    )
    print("Generated recurrences", json.dumps(measure(generators())), flush=True)
