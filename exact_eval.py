"""Changing vocabularies, sequence operators and local grid filters. No benchmarks."""

from exact_memory import teach, read, ask
from pathlib import Path
import tempfile, random


def evaluate(db):
    rng = random.Random(1077)

    def rand(k):
        return [rng.randint(-3, 3) for _ in range(k)]

    def sequence(key, coef, n):
        x = rand(n)
        y = []
        a, b, c, d, e = coef
        for i, v in enumerate(x):
            y.append(a * v + b * (y[-1] if y else 0) + c * i + d * v * v + e)
        return dict(kind="sequence", name=key, input=x, answer=y)

    def stencil(key, weights, h, w):
        g = [rand(w) for i in range(h)]

        def pixel(i, j):
            return sum(
                weights[k] * g[i + u][j + v]
                for k, (u, v) in enumerate(
                    [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)]
                )
                if 0 <= i + u < h and 0 <= j + v < w
            )

        return dict(
            kind="stencil",
            name=key,
            input=g,
            answer=[[pixel(i, j) for j in range(w)] for i in range(h)],
        )

    def basket(prices):
        ids = rng.sample(sorted(prices), rng.randint(1, 4))
        x = {s: rng.randint(1, 7) for s in ids}
        return dict(input=x, answer=sum(v * prices[k] for k, v in x.items()))

    prices = {}
    teach(db, [dict(input={"free": 1}, answer=0)])
    probes = []
    previous = []
    checked = labels = total = regressions = 0
    for epoch in range(12):
        key = f"rule{epoch}"
        prices.update({f"p{epoch}_{j}": rng.randint(1, 99) for j in range(5)})
        pool = [basket(prices) for _ in range(100)]
        ids = ask(db, [dict(input=c["input"]) for c in pool])
        labels += len(ids)
        total += len(pool)
        a, b, c, d, e = rand(5)
        coef = a, b % 3 - 1, c, d, e
        filt = rand(9)
        training = (
            [pool[i] for i in ids]
            + [sequence(key, coef, n) for n in (5, 7, 9)]
            + [stencil(key, filt, 5, 5)]
        )
        teach(db, training)
        assert not ask(db, pool)
        old = read(db, probes)
        checked += sum(x is not None for x in previous)
        regressions += sum(x is not None and y != x for x, y in zip(previous, old))
        new = (
            [basket(prices) for _ in range(12)]
            + [sequence(key, coef, 17) for _ in range(5)]
            + [stencil(key, filt, 8, 9) for _ in range(3)]
        )
        # Discard accidentally repeated small baskets.
        new = [c for c in new if c not in pool and c not in probes]
        probes.extend(new)
        previous = old + read(db, new)
    print(
        "active labels",
        labels,
        "of",
        total,
        "retention checks",
        checked,
        "regressions",
        regressions,
    )
    for kind in ("items", "sequence", "stencil"):
        rows = [
            (x, y["answer"])
            for x, y in zip(previous, probes)
            if y.get("kind", "items") == kind
        ]
        print(
            kind,
            len(rows),
            "correct",
            sum(x == y for x, y in rows),
            "unknown",
            sum(x is None for x, y in rows),
        )
    assert regressions == 0


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as root:
        evaluate(Path(root) / "study.sqlite")
