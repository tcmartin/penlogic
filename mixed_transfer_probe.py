"""Measure cross-task interference across a growing library of small procedures."""

from procedures import process
import random


def turn(t):
    return dict(role="user", content=t)


def lesson(name, f):
    return turn(
        "Teach "
        + name
        + ": "
        + "; ".join(f"{x} -> {f(x)}" for x in (1, 2, 4, 7, 10, 13))
    )


def trial(prior):
    ops = {
        "double": lambda x: 2 * x + 1,
        "offset": lambda x: x - 6,
        "square": lambda x: x * x,
        "distance": lambda x: abs(x - 6),
        "abs": lambda x: abs(x),
        "floor": lambda x: x // 3,
        "residue": lambda x: x % 5,
        "reflect": lambda x: 10 - x,
    }
    pairs = [(a, b) for a in ops for b in ops if a != b]
    random.Random(206).shuffle(pairs)
    history = []
    if prior:
        for label, op in ops.items():
            h = lesson(label, op)
            if label == "abs":
                h = turn("Teach abs: -3 -> 3; 0 -> 0; 7 -> 7")
            if label == "distance":
                continue
            history.append(h)
        history.append(lesson("distance", ops["distance"]))

    def probe(i):
        a, b = pairs[i]
        hits = bad = miss = 0
        for x in (-11, -2, 0, 3, 22):
            answer = process(history + [turn(f"Apply composite{i}: {x}")])
            if answer == str(ops[b](ops[a](x))):
                hits += 1
            elif answer.startswith("I "):
                miss += 1
            else:
                bad += 1
        return hits, bad, miss

    start = []
    for i, (a, b) in enumerate(pairs):
        history.append(lesson("composite" + str(i), lambda x: ops[b](ops[a](x))))
        start.append(probe(i))
    end = [probe(i) for i in range(len(pairs))]
    print(
        "prior",
        prior,
        "hits, wrong, refusals",
        list(map(sum, zip(*end))),
        "changed tasks",
        sum(a != b for a, b in zip(start, end)),
        flush=True,
    )


if __name__ == "__main__":
    trial(False)
    trial(True)
