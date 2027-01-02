"""Compare one extra teacher answer, chosen by disagreement or at random, on fresh inputs."""

from mixed_transfer_probe import turn, lesson
from procedures import process
import random, re, sys


def test(seed=None):
    rng = random.Random(132009 if seed is None else seed)
    a1, b1, offset, divisor, mod, axis = (
        (3, -11, 8, 4, 7, 16)
        if seed is None
        else (
            rng.randint(2, 9),
            rng.randint(-20, 20),
            rng.randint(1, 19),
            rng.randint(2, 6),
            rng.randint(3, 9),
            rng.randint(4, 27),
        )
    )
    ops = {
        "linear": lambda x: a1 * x + b1,
        "translate": lambda x: x + offset,
        "square": lambda x: x * x,
        "abs": abs,
        "floor": lambda x: x // divisor,
        "remainder": lambda x: x % mod,
        "reverse": lambda x: axis - x,
    }
    priors = [
        lesson(k, v) if k != "abs" else turn("Teach abs: -4 -> 4; 1 -> 1; 9 -> 9")
        for k, v in ops.items()
    ]
    totals = [0, 0, 0]
    changed = 0
    for a, f in ops.items():
        for b, g in ops.items():
            if a == b:
                continue
            rule = lambda x: g(f(x))
            history = priors + [lesson("work", rule)]
            m = re.search(
                r"return for (-?\d+)\?", process(history + [turn("/probe work")])
            )
            q = int(m[1]) if m else None
            random_x = rng.choice([-1, 0, -4, -9, 9, -16, 16, 25, -32, 32, 63, 101])
            changed += int(m is not None)
            fresh = rng.sample(
                [
                    i
                    for i in range(-100, 101)
                    if i not in (1, 2, 4, 7, 10, 13, q, random_x)
                ],
                8,
            )
            for i, x in enumerate([None, random_x if m else None, q]):
                turns = history + (
                    [turn(f"Teach work: {x} -> {rule(x)}")] if x is not None else []
                )
                for y in fresh:
                    totals[i] += int(
                        process(turns + [turn(f"Apply work: {y}")]) == str(rule(y))
                    )
    print(
        "seed",
        seed,
        "lessons",
        42,
        "additional answers in each feedback arm",
        changed,
        "no feedback, random, active hits",
        totals,
        "of",
        42 * 8,
        flush=True,
    )
    return [changed, *totals]


if __name__ == "__main__":
    test()
    if "--replicate" in sys.argv:
        rows = [test(s) for s in range(9751, 9761)]
        print(
            "replication only, answers and hits", list(map(sum, zip(*rows))), "of", 3360
        )
