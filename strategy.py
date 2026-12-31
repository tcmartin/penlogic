"""Learn a search order and reuse it in domains with independent state representations."""

import heapq, json, random
from pathlib import Path
from itertools import count

POLICY = Path(__file__).with_name("strategy.json")


def search(problem, weights=None, budget=80, limit=100):
    start, expand, distance = problem
    w, p = json.loads(POLICY.read_text()) if weights is None else weights
    serial = count()
    seen = {start: 0}
    queue = [(0, next(serial), start, (), distance(start), 0)]
    for i in range(budget):
        if not queue:
            break
        _, _, state, path, h, cost = heapq.heappop(queue)
        if h == 0:
            return path, i + 1
        d = len(path) + 1
        if d > limit or d - 1 > seen[state]:
            continue
        for move, s in expand(state):
            if seen.get(s, limit + 1) <= d:
                continue
            seen[s] = d
            remaining = distance(s)
            back = cost + max(0, remaining - h)
            priority = d + w * remaining + p * back
            heapq.heappush(
                queue, (priority, next(serial), s, path + (move,), remaining, back)
            )
    return None, budget


def lake(rows):
    n = len(rows)

    def expand(state):
        for a, (dx, dy) in enumerate([(-1, 0), (0, 1), (1, 0), (0, -1)]):
            x, y = state[0] + dx, state[1] + dy
            if 0 <= x < n and 0 <= y < n and rows[y][x] != "H":
                yield a, (x, y)

    return (0, 0), expand, lambda s: 2 * (n - 1) - sum(s)


def fit():
    from gymnasium.envs.toy_text.frozen_lake import generate_random_map

    train = [lake(generate_random_map(size=10, p=0.73, seed=i)) for i in range(200)]

    def loss(pair):
        runs = [search(t, pair, 45) for t in train]
        return sum(
            120 if path is None else steps + 2 * len(path) for path, steps in runs
        )

    results = [
        (loss((w, p)), w, p)
        for w in (0, 0.5, 1, 1.2, 1.5, 2, 3, 5, 10)
        for p in (0, 1, 3)
    ]
    total, w, p = min(results)
    print("FrozenLake training loss", total, "weights", w, p)
    POLICY.write_text(json.dumps([w, p]) + "\n")


# Each operator pairs semantics with a Python source template. No user code runs.
OPS = {
    "x[::-1]": lambda x: x[::-1],
    "x[1:]": lambda x: x[1:],
    "x[:-1]": lambda x: x[:-1],
    "x[::2]": lambda x: x[::2],
    "x[1::2]": lambda x: x[1::2],
    "x.upper()": str.upper,
    "x.lower()": str.lower,
    "x.swapcase()": str.swapcase,
    "x.strip()": str.strip,
    "x.title()": str.title,
    "''.join(sorted(x))": lambda x: "".join(sorted(x)),
    "''.join(dict.fromkeys(x))": lambda x: "".join(dict.fromkeys(x)),
    "x.replace(' ', '_')": lambda x: x.replace(" ", "_"),
    "x.replace('-', '')": lambda x: x.replace("-", ""),
    "x[1:] + x[:1]": lambda x: x[1:] + x[:1],
    "x[-1:] + x[:-1]": lambda x: x[-1:] + x[:-1],
}


def edit(a, b):
    if a == b:
        return 0
    row = list(range(len(b) + 1))
    for i, c in enumerate(a):
        new = [i + 1]
        for j, v in enumerate(b):
            new.append(min(new[-1] + 1, row[j + 1] + 1, row[j] + (c != v)))
        row = new
    return row[-1]


def synthesis(pairs, prune=False):
    from collections import Counter
    from functools import lru_cache

    if (
        not isinstance(pairs, list)
        or not 1 <= len(pairs) <= 10
        or not all(
            isinstance(pair, (list, tuple))
            and len(pair) == 2
            and all(type(x) == str and len(x) <= 64 for x in pair)
            for pair in pairs
        )
    ):
        raise ValueError("Use 1 to 10 pairs of short strings")
    before, after = zip(*pairs)

    # For ASCII inputs, a primitive can drop or reorder characters, change
    # their case or turn spaces into underscores, but cannot add new ones.
    def bag(x):
        return Counter(x.lower().replace(" ", "_"))

    needs = list(map(bag, after))

    @lru_cache(maxsize=8192)
    def feasible(i, x):
        target = after[i]
        if not x.isascii():
            return True
        if len(x) < len(target) or x.count(" ") < target.count(" "):
            return False
        have = bag(x)
        return all(have[c] >= n for c, n in needs[i].items())

    cached = lru_cache(maxsize=8192)(edit)

    def expand(state):
        for expr, fn in OPS.items():
            new = tuple(map(fn, state))
            if not prune or all(feasible(i, x) for i, x in enumerate(new)):
                yield expr, new

    def h(state):
        return sum(cached(s, t) for s, t in zip(state, after)) / len(state)

    return before, expand, h


def program(path):
    return (
        "def transform(x):\n"
        + "".join("    x = " + op + "\n" for op in path)
        + "    return x"
    )


def solve(pairs, weights=(1, 0), budget=120):
    path, _ = search(synthesis(pairs, True), weights, budget, 6)
    return program(path) if path is not None else None


def stacks(start, goal):
    # Three labeled shelves. Only the last item is accessible.
    def expand(state):
        for i, s in enumerate(state):
            if s:
                for j in range(3):
                    if i != j:
                        new = list(state)
                        new[i] = s[:-1]
                        new[j] += s[-1]
                        yield (i, j), tuple(new)

    def h(state):
        return sum(
            len(s)
            - next(
                (i for i, (a, b) in enumerate(zip(s, t)) if a != b), min(len(s), len(t))
            )
            for s, t in zip(state, goal)
        )

    return tuple(start), expand, h


if __name__ == "__main__":
    import sys

    if "--fit" in sys.argv:
        fit()
    else:
        print(solve(json.load(sys.stdin)) or "No match found")
