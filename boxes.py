"""Learn a Dots and Boxes heuristic from solved small boards, then transfer it to larger ones."""

from functools import lru_cache
from collections import defaultdict, Counter
from itertools import combinations
import random


class Board:
    def __init__(self, h, w):
        self.cell = []
        vertical = (h + 1) * w
        self.n = vertical + (w + 1) * h
        self.links = defaultdict(list)
        for y in range(h):
            for x in range(w):
                top = y * w + x
                left = vertical + y * (w + 1) + x
                ids = [top, top + w, left, left + 1]
                mask = sum(1 << i for i in ids)
                self.cell.append(mask)
                for i in ids:
                    self.links[1 << i].append(mask)

    def moves(self, s):
        while s:
            e = s & -s
            yield e
            s -= e

    def gain(self, s, e):
        return sum((mask & s) == e for mask in self.links[e])

    def value(self, s, e):
        k = self.gain(s, e)
        return k + (1 if k else -1) * self.best(s ^ e)

    @lru_cache(None)
    def best(self, s):
        return max((self.value(s, e) for e in self.moves(s)), default=0)

    def features(self, s, e):
        # Count missing sides, not absolute board coordinates or edge identifiers.
        affected = tuple(sorted(bin(s & m).count("1") for m in self.links[e]))
        rest = [bin((s ^ e) & m).count("1") for m in self.cell]
        rich = (
            affected,
            min(3, rest.count(1)),
            min(3, rest.count(2)),
            min(2, rest.count(3) + rest.count(4)),
        )
        return [rich, rich[:3], rich[:2], rich[:1]]

    def greedy(self, s, e):
        return self.gain(s, e), -sum(bin(s & m).count("1") == 2 for m in self.links[e])


def train():
    counts = Counter()
    total = Counter()
    for h, w in [(1, 2), (1, 3), (2, 2)]:
        b = Board(h, w)
        for s in range(1, 1 << b.n):
            for e in b.moves(s):
                regret = b.best(s) - b.value(s, e)
                for k in b.features(s, e):
                    total[k] += regret
                    counts[k] += 1
    return {k: -total[k] / n for k, n in counts.items()}


def rank(model, b, s, e):
    keys = b.features(s, e)
    return next((model[k] for k in keys if k in model), -10), b.greedy(s, e)


def transfer(model):
    b = Board(2, 3)
    rng = random.Random(672)
    states = set()
    while len(states) < 2000:
        states.add(sum(1 << j for j in rng.sample(range(b.n), rng.randint(5, 9))))
    stats = Counter()
    example = None
    for s in sorted(states):
        moves = list(b.moves(s))
        rng.shuffle(moves)
        g = max(moves, key=lambda e: b.greedy(s, e))
        learned = max(moves, key=lambda e: rank(model, b, s, e))
        forced = all(
            b.gain(s, e) < b.gain(s, g) for e in moves if b.value(s, e) == b.best(s)
        )
        stats["forced"] += forced
        for tag, a in [("greedy", g), ("learned", learned)]:
            loss = b.best(s) - b.value(s, a)
            stats[tag + " optimal"] += loss == 0
            stats[tag + " regret"] += loss
            stats[tag + " sacrifices"] += forced and loss == 0
        if forced and b.value(s, learned) == b.best(s) and example is None:
            example = {
                "open edges": [e.bit_length() - 1 for e in sorted(moves)],
                "greedy": g.bit_length() - 1,
                "learned": learned.bit_length() - 1,
                "greedy gain": b.gain(s, g),
                "learned gain": b.gain(s, learned),
                "greedy margin": b.value(s, g),
                "learned margin": b.value(s, learned),
            }
    print("2x3 test", len(states), dict(stats))
    print("first correct sacrifice", example)


if __name__ == "__main__":
    transfer(train())
