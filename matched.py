"""Post-hoc control: expose every learned fragment without its grouping."""

import random, sys
from pathlib import Path
from discover import learn
from extrapolate import inputs, transform
from induction import run
from fragments import fragmented
from list_eval import TEST, examples


if __name__ == "__main__":
    root = Path(sys.argv[1])
    templates = learn(root)
    for depth in (2, 6):
        solved = 0
        for task in TEST:
            data = examples(root, task)
            p = fragmented(data[:8], templates, depth)
            solved += all(run(p, x) == y for x, y in data[8:])
        print("fragments depth", depth, "perfect", solved)
    rng = random.Random(471)
    train = [inputs(rng, n) for n in range(6, 14)]
    test = [inputs(rng, rng.randint(20, 80)) for _ in range(200)]
    for position in ("low", "high", "middle"):
        for action in ("remove", "rotate", "duplicate_prefix", "swap_next"):
            demos = [(x, transform(x, position, action)) for x in train]
            print(
                position,
                action,
                *[
                    sum(run(p, x) == transform(x, position, action) for x in test)
                    for p in (fragmented(demos, templates, d) for d in (2, 6))
                ],
            )
