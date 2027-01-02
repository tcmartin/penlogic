"""Blind action access during learning. Inspect the simulator only for post-fit equivalence."""

import json, random, sys, time
from pathlib import Path
from collections import deque
from trace_school import School, follow, plan, save

MOVES = {"north": (0, -1), "south": (0, 1), "east": (1, 0), "west": (-1, 0)}


def warehouse(seed, n=5):
    r = random.Random(seed)
    cells = [(i, j) for i in range(n) for j in range(n)]
    home = (0, 0)
    pickup = (n - 1, n - 1)

    def neighbor(p, a):
        x, y = MOVES[a]
        return (p[0] + x, p[1] + y)

    links = set()
    reached = {home}
    while len(reached) < len(cells):
        p, q = r.choice(
            [
                (p, neighbor(p, a))
                for p in sorted(reached)
                for a in MOVES
                if neighbor(p, a) in cells and neighbor(p, a) not in reached
            ]
        )
        reached.add(q)
        links.update([(p, q), (q, p)])
    for p in cells:
        for a in ("south", "east"):
            q = neighbor(p, a)
            if q in cells and r.random() < 0.25:
                links.update([(p, q), (q, p)])
    states = [(p, carry) for carry in (False, True) for p in cells]
    table = []
    for p, carry in states:
        row = {}
        for a in MOVES:
            q = neighbor(p, a)
            if (p, q) not in links:
                q, c, o = p, carry, "wall"
            elif q == pickup and not carry:
                c, o = True, "loaded"
            elif q == home and carry:
                c, o = False, "delivered"
            else:
                c, o = carry, "moved"
            row[a] = [states.index((q, c)), o]
        table.append(row)
    return table


def equivalent(a, b):
    queue = deque([(0, 0)])
    seen = {(0, 0)}
    while queue:
        i, j = queue.popleft()
        for action, (x, out) in a[i].items():
            y, guess = b[j][action]
            if out != guess:
                return False
            if (x, y) not in seen:
                queue.append((x, y))
                seen.add((x, y))
    return True


def execute(world, prefix, path):
    if not path:
        return False
    outputs = follow(world, prefix + path)[1]
    return outputs[-1] == "delivered"


def main(folder, start, count):
    folder.mkdir()
    rng = random.Random(10345)
    totals = [0] * 6
    t = time.monotonic()
    for seed in range(start, start + count):
        world = warehouse(seed)
        learner = School(tuple(MOVES), lambda seq: follow(world, seq)[1])
        model = learner.learn(seed)
        save(model, folder / f"warehouse{seed}.json")
        equal = equivalent(world, model)
        wins = optimal = base = 0
        for _ in range(16):
            prefix = rng.choices(list(MOVES), k=60)
            path = plan(model, "delivered", prefix)
            exact = plan(world, "delivered", prefix)
            success = execute(world, prefix, path)
            wins += success
            optimal += success and len(path) == len(exact)
            base += execute(world, prefix, plan(model, "delivered"))
        data = [int(equal), wins, optimal, base, len(learner.traces), learner.steps]
        totals = [x + y for x, y in zip(data, totals)]
        print(
            seed,
            len(model),
            "states",
            len(learner.suffixes),
            "suffixes",
            data,
            flush=True,
        )
    print(
        "worlds",
        count,
        "episodes",
        16 * count,
        "equivalent, hits, optimal, reset plan hits, queries, actions",
        totals,
        "elapsed",
        round(time.monotonic() - t, 2),
        flush=True,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
