"""Learn the remaining margin of connected groups from smaller boards."""

from boxes import Board
from functools import lru_cache
from collections import Counter, defaultdict
import random


def signature(b, s):
    remaining = [s & m for m in b.cell if m & s]
    groups = []
    while remaining:
        group = [remaining.pop()]
        for a in group:
            for i in range(len(remaining) - 1, -1, -1):
                if remaining[i] & a:
                    group.append(remaining.pop(i))
        groups.append(
            tuple(
                sorted(
                    (bin(m).count("1"), sum(bool(m & n) for n in group) - 1)
                    for m in group
                )
            )
        )
    return tuple(sorted(groups))


def fit():
    counts = Counter()
    total = Counter()
    for h, w in [(2, 2), (2, 3)]:
        b = Board(h, w)
        for s in range(1 << b.n):
            if bin(s).count("1") > 8 or any(bin(s & m).count("1") > 2 for m in b.cell):
                continue
            k = signature(b, s)
            counts[k] += 1
            total[k] += b.best(s)
    return {k: total[k] / n for k, n in counts.items()}


def estimate(model, k):
    if k in model:
        return model[k]
    # Approximate a novel combination by its most similar known subgames.
    votes = []
    for i in range(len(k)):
        sub = k[:i] + k[i + 1 :]
        if sub in model:
            votes.append(model[sub])
    return sum(votes) / len(votes) if votes else 0


def chooser(b, model, depth):
    @lru_cache(maxsize=80000)
    def value(s, d):
        if not s:
            return 0
        if d == 0:
            return estimate(model, signature(b, s)) if model else 0
        return max(score(s, e, d) for e in b.moves(s))

    def score(s, e, d):
        k = b.gain(s, e)
        return k + (1 if k else -1) * value(s ^ e, d - 1)

    return lambda s, moves: max(
        moves, key=lambda e: (score(s, e, depth), b.greedy(s, e))
    )


def test(h=3, w=3, seed=331911, chains=True):
    model = fit()
    b = Board(h, w)
    rng = random.Random(seed)
    states = set()
    while len(states) < 1000:
        s = sum(1 << i for i in rng.sample(range(b.n), rng.randint(6, 9)))
        if not chains or all(bin(s & m).count("1") <= 2 for m in b.cell):
            states.add(s)
    stats = Counter()
    example = None
    policies = {
        "greedy": chooser(b, {}, 1),
        "lookahead": chooser(b, {}, 3),
        "learned": chooser(b, model, 3),
    }
    for s in sorted(states):
        moves = list(b.moves(s))
        rng.shuffle(moves)
        choices = {k: fn(s, moves) for k, fn in policies.items()}
        best = b.best(s)
        forced = max(b.gain(s, e) for e in moves if b.value(s, e) == best) < max(
            b.gain(s, e) for e in moves
        )
        stats["forced"] += forced
        for k, e in choices.items():
            regret = best - b.value(s, e)
            stats[k + " optimal"] += regret == 0
            stats[k + " sacrifices"] += forced and regret == 0
            stats[k + " regret"] += regret
        if (
            forced
            and b.value(s, choices["learned"]) == best
            and b.value(s, choices["lookahead"]) != best
            and example is None
        ):
            example = (
                [e.bit_length() - 1 for e in sorted(moves)],
                {
                    k: (e.bit_length() - 1, b.gain(s, e), b.value(s, e))
                    for k, e in choices.items()
                },
            )
    print("signatures", len(model), "positions", len(states), dict(stats))
    print("first extra sacrifice", example)


if __name__ == "__main__":
    import sys

    if "--stress" in sys.argv:
        test(3, 4, 775133, False)
    else:
        test()
