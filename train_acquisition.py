"""Cross-domain contextual bandit. Collect all counterfactual rewards in training only."""

import sys, random, json
from pathlib import Path
import numpy as np
from meta_icl import classify
from selector_eval import sets
from ask_example import evidence


def collect(groups, seed, count):
    rng = random.Random(seed)
    weights = {"linear": [8.0] + [0.0] * 9}
    for _ in range(count):
        rows = [rng.sample(g, 5) for g in rng.sample(groups, 3)]
        hints = [(x, c) for c, row in enumerate(rows) for x in row[:2]]
        pool = [(x, c) for c, row in enumerate(rows) for x in row[2:4]]
        rng.shuffle(pool)
        target = rng.randrange(3)
        query = rows[target][-1]
        feats = evidence(
            [x for x, c in hints], [c for x, c in hints], query, [x for x, c in pool]
        )
        hits = [int(classify(hints + [p], query, weights) == target) for p in pool]
        before = int(classify(hints, query, weights) == target)
        yield feats, hits, before


def optimize(x, reward):
    rng = np.random.default_rng(4941)
    w = np.array([1.0, 0, 0, 0, 0, 0])

    def fit(w):
        z = x @ w
        p = np.exp(z - z.max(1, keepdims=True))
        return (p * reward).sum(1).dot(1 / p.sum(1))

    for scale in [4, 2, 1, 0.25]:
        for step in range(80):
            t = np.clip(w + scale * rng.normal(size=len(w)), -10, 10)
            if fit(t) > fit(w):
                w = t
    return w


def main(data, folder, wordnet, count):
    rows = []
    for name, groups in sets(data, folder, wordnet):
        rows.extend(collect(groups, 98056, count))
        print("collected", name, len(rows), flush=True)
    x, rewards, before = map(np.array, zip(*rows))
    held = []
    for i in range(5):
        test = np.arange(len(x)) // count == i
        policy = optimize(x[~test], rewards[~test])
        held.extend(rewards[test][np.arange(count), (x[test] @ policy).argmax(1)])
    print(
        "before, expected random, nearest, trained, oracle",
        before.sum(),
        rewards.mean(1).sum(),
        rewards[np.arange(len(x)), x[:, :, 0].argmax(1)].sum(),
        sum(held),
        rewards.max(1).sum(),
        "of",
        len(rows),
        flush=True,
    )
    (folder / "acquisition.json").write_text(json.dumps(optimize(x, rewards).tolist()))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
