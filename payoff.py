"""Generated delayed payoff check. Both planners receive the exact same transitions."""

from horizon import Planner
import random


def run(seed, discount):
    rng = random.Random(seed)
    p = Planner(seed, discount)
    n = rng.randint(4, 15)
    goal = rng.randrange(4)
    tempting = (goal + 1) % 4
    # Pay an up-front cost to enter the profitable route, or cash out now.
    edges = [
        (
            0,
            j,
            -0.25 if j == goal else (0.45 if j == tempting else 0.1),
            1 if j == goal else None,
        )
        for j in range(4)
    ]
    optimal = [goal]
    for i in range(1, n + 1):
        good = rng.randrange(4)
        optimal.append(good)
        for j in range(4):
            edges.append(
                (
                    i,
                    j,
                    (3 if i == n else -0.025) if j == good else -0.3,
                    i + 1 if i < n and j == good else None,
                )
            )
    rng.shuffle(edges)
    for e in edges:
        p.observe(*e)
    return all(p.choose(i, range(4), False) == a for i, a in enumerate(optimal))


if __name__ == "__main__":
    for d in [0, 0.94]:
        print(
            "discount",
            d,
            "complete paths",
            sum(run(i, d) for i in range(300)),
            "of 300",
        )
