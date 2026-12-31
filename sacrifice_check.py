"""Stress the frozen learner with two disjoint chains, one already opened."""

from chains import Board, chooser
from reasoning import values
import random
from collections import Counter


def states(b):
    # Paths through adjacent cells. The unopened path has two exposed ends.
    border = {c: [e for e in b.moves(c) if len(b.links[e]) == 1] for c in b.cell}

    def paths(used, mask):
        last = used[-1]
        if 3 <= len(used) <= 7:
            for exit in border[last]:
                yield set(used), mask | exit
        if len(used) < 7:
            for c in b.cell:
                if c not in used and c & last:
                    yield from paths(used + [c], mask | (c & last))

    opened = [
        ({a, c}, (a & c) | e)
        for a in b.cell
        for c in b.cell
        if a != c and a & c
        for e in border[c]
    ]
    for c in b.cell:
        for edge in border[c]:
            for cells, s in paths([c], edge):
                for a, t in opened:
                    if not cells & a:
                        yield s | t


def run():
    b = Board(3, 4)
    rng = random.Random(621)
    sample = rng.sample(sorted(set(states(b))), 500)
    players = {
        "greedy": chooser(b, {}, 1),
        "three": chooser(b, {}, 3),
        "transfer": chooser(b, values(), 3),
    }
    stats = Counter()
    for s in sample:
        moves = list(b.moves(s))
        rng.shuffle(moves)
        picks = {name: player(s, moves) for name, player in players.items()}
        val = b.best(s)
        forced = max(b.gain(s, e) for e in moves if b.value(s, e) == val) < max(
            b.gain(s, e) for e in moves
        )
        stats["forced"] += forced
        for name, e in picks.items():
            stats[name + " optimal"] += b.value(s, e) == val
            stats[name + " sacrifice"] += forced and b.value(s, e) == val
    print("structured 3x4 cases", len(sample), dict(stats))


if __name__ == "__main__":
    run()
