"""Learn a shallow decision tree predicting a stone's loss in the next 20 plies."""

from pathlib import Path
import json, sys
from go19 import new, coord


def features(child, p):
    y, x = p
    g = child.lib_tracker.groups[child.lib_tracker.group_index[p]]
    area = child.board[max(0, y - 2) : y + 3, max(0, x - 2) : x + 3]
    return [
        len(g.liberties),
        len(g.stones),
        int((area == g.color).sum()),
        int((area == -g.color).sum()),
        min(y, x, 18 - x, 18 - y),
        child.n,
    ]


def records(path):
    pos = new()
    states = []
    for line in path.read_text().splitlines():
        c, move = line.split()
        p = coord(move)
        pos = pos.play_move(p)
        states.append((c, p, pos))
    assert pos.is_game_over()
    for i, (c, p, child) in enumerate(states[:-20]):
        if c == path.stem and p is not None:
            taken = any(
                s.board[p] != child.board[p] for _, _, s in states[i + 1 : i + 21]
            )
            yield features(child, p), int(taken)


def fit(rows, depth=3):
    def loss(xs):
        n = len(xs)
        ones = sum(y for _, y in xs)
        return ones * (n - ones) / n

    best = loss(rows)
    split = None
    if depth:
        for j in range(len(rows[0][0])):
            for t in sorted({x[j] for x, _ in rows}):
                left = [r for r in rows if r[0][j] <= t]
                right = [r for r in rows if r[0][j] > t]
                if min(len(left), len(right)) < 15:
                    continue
                score = loss(left) + loss(right)
                if score < best - 1:
                    best = score
                    split = j, t, left, right
    if split is None:
        return (1 + sum(y for _, y in rows)) / (2 + len(rows))
    j, t, left, right = split
    return [j, t, fit(left, depth - 1), fit(right, depth - 1)]


def predict(tree, x):
    while isinstance(tree, list):
        j, t, a, b = tree
        tree = a if x[j] <= t else b
    return tree


def evaluate(tree, rows):
    return round(sum((predict(tree, x) - y) ** 2 for x, y in rows) / len(rows), 5)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    train = list(records(folder / "B.txt"))
    tree = fit(train)
    local = fit([(x[:-1], y) for x, y in train])
    phase = fit([(x[-1:], y) for x, y in train])
    models = dict(all=tree, local=local, phase=phase)
    prior = sum(y for _, y in train) / len(train)
    print("training stones", len(train), "base rate", prior, "tree", tree)
    if "--fit" in sys.argv:
        Path("risk.json").write_text(json.dumps(models) + "\n")
    else:
        assert json.loads(Path("risk.json").read_text()) == models
        test = list(records(folder / "W.txt"))
        print(
            "test stones",
            len(test),
            "lost",
            sum(y for _, y in test),
            "Brier constant",
            evaluate(prior, test),
            "tree",
            evaluate(tree, test),
        )

        print(
            "Brier local",
            evaluate(local, test),
            "phase only",
            evaluate(phase, [(x[-1:], y) for x, y in test]),
        )
