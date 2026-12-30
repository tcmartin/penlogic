"""Purpose-built operator probes, separate from the held-out benchmark."""

import random, sys
from collections import deque
from pathlib import Path
from discover import learn
from induction import induce, run
from list_eval import scramble


def transform(x, position, action):
    y = list(x)
    index = {"low": y.index(min(y)), "high": y.index(max(y)), "middle": len(y) // 2}[
        position
    ]
    if action == "remove":
        y.pop(index)
    if action == "rotate":
        y = deque(y)
        y.rotate(-index)
    if action == "duplicate_prefix":
        for i in range(index):
            y.append(x[i])
        y = deque(y)
        y.rotate(index)
    if action == "swap_next" and index + 1 < len(y):
        y[index], y[index + 1] = y[index + 1], y[index]
    return tuple(y)


def inputs(rng, n):
    x = [rng.randrange(2, 19) for _ in range(n)]
    # Duplicate extrema so "remove all" and "remove the first" give different results.
    for i, v in zip(rng.sample(range(n), 4), [1, 19, 1, 19]):
        x[i] = v
    return tuple(x)


if __name__ == "__main__":
    templates = learn(Path(sys.argv[1]))
    rng = random.Random(471)
    train = [inputs(rng, n) for n in range(6, 14)]
    test = [inputs(rng, rng.randint(20, 80)) for _ in range(200)]
    print("200 longer probes each: scratch scrambled reuse")
    for position in ("low", "high", "middle"):
        for action in ("remove", "rotate", "duplicate_prefix", "swap_next"):
            demos = [(x, transform(x, position, action)) for x in train]
            counts = []
            for operators in [(), scramble(templates), templates]:
                p, _ = induce(demos, 6, operators)
                counts.append(
                    sum(run(p, x) == transform(x, position, action) for x in test)
                )
            print(position, action, *counts)
