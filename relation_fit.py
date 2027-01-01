"""Learn a direction of increasing generality and a metric for category matching."""

import json, random, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from relation_data import partition
from weight_space import Space, ROOT, WIDTHS


def matrices(root, s):
    for m, w in zip(s.maps, WIDTHS):
        yield np.frombuffer(m, dtype="i1").reshape(-1, w)
    for name in ["input" + str(j) for j in range(6)] + [
        "output" + str(j) for j in range(3)
    ]:
        yield np.memmap(
            root / "relations" / name, dtype="i1", mode="r", shape=(len(s.index), 256)
        )


def cases(edges, seed):
    rng = random.Random(seed)
    parents = defaultdict(set)
    for a, b in edges:
        parents[a].add(b)
    pool = sorted(set(b for a, b in edges))
    result = []
    for a, b in edges:
        other = rng.sample([x for x in pool if x not in parents[a] and x != a], 4)
        result.append([a, b] + other)
    return np.asarray(result)


def hard_cases(edges, s):
    # Choose the four most similar other parent words using the older output table.
    parents = defaultdict(set)
    for a, b in edges:
        parents[a].add(b)
    pool = np.array(sorted(set(b for a, b in edges)))
    x = np.frombuffer(s.maps[4], dtype="i1").reshape(-1, 512)[pool].astype("f")
    x /= np.maximum(1.0e-8, np.linalg.norm(x, axis=1, keepdims=True))
    order = np.argsort(-(x @ x.T), axis=1)
    output = []
    for a, b in edges:
        near = pool[order[np.searchsorted(pool, b)]]
        output.append([a, b] + [t for t in near if t not in parents[a] and t != a][:4])
    return np.array(output)


def ridge(x, y, l2):
    return np.linalg.solve(x.T @ x + l2 * np.eye(x.shape[1]), x.T @ y)


def indices(edges, s):
    return [(s.index[a], s.index[b]) for a, b in edges]


def signals(root, s, train, all_cases, scramble=False):
    a, b = np.asarray(train).T
    left = np.repeat(all_cases[:, 0], 5)
    right = all_cases[:, 1:].ravel()
    perm = np.random.default_rng(386).permutation(len(s.index))
    scores = []
    features = []
    cache = {}
    for j, raw in enumerate(matrices(root, s)):
        x = raw.astype("f")
        x /= np.maximum(1.0e-8, np.linalg.norm(x, axis=1, keepdims=True))
        if scramble:
            x = x[perm]
        d = x[b] - x[a]
        # Pairwise ridge, with the reverse examples implicit in the zero intercept.
        scores.append(x @ ridge(d, np.ones(len(d)), 5.0))

        def dots(u, v):
            return np.einsum("ij,ij->i", u[left], v[right])

        features.append(dots(x, x))
        if 5 <= j <= 10:
            cache[j] = x
        if j >= 11:
            for h in range(2):
                u = cache.pop(5 + 2 * (j - 11) + h)
                features.extend([dots(u, x), dots(x, u)])
    return np.stack(scores, axis=1), np.stack(features, axis=1).reshape(
        len(all_cases), 5, -1
    )


def columns(n):
    if n <= 5:
        return list(range(n))
    return list(range(26))


def metric(f, n):
    # When including all channels, add aligned directional gate/down and up/down products.
    f = f[:, :, : len(columns(n))]
    x = (f - f.mean(1, keepdims=True)).reshape(-1, f.shape[2])
    return ridge(x, np.tile([0.8, -0.2, -0.2, -0.2, -0.2], len(f)), 0.3)


def score(f, w):
    z = f[:, :, : len(w)] @ w
    return z[:, 0] > z[:, 1:].max(1)


def genericity(x, edges):
    a, b = np.asarray(edges).T
    return x[b] > x[a]


def run(root, s, groups, final):
    tr, dev, test = [indices(g["kind"], s) for g in groups]
    if final:
        tr += dev
    hold = test if final else dev
    rows = np.vstack([cases(tr, 239), cases(hold, 631), hard_cases(hold, s)])
    print("training", len(tr), "held out", len(hold), "final", final, flush=True)
    words = list(s.index)
    print(
        "shorter word broader",
        sum(len(words[b]) < len(words[a]) for a, b in hold),
        "ties",
        sum(len(words[b]) == len(words[a]) for a, b in hold),
    )
    print("earlier token broader", sum(b < a for a, b in hold))
    for scramble in [False, True]:
        direction, feat = signals(root, s, tr, rows, scramble)
        for n, model in [(1, "input"), (5, "old"), (14, "all")]:
            weights = metric(feat[: len(tr)], n)
            rank = score(feat[len(tr) : len(tr) + len(hold)], weights)
            hard = score(feat[-len(hold) :], weights)
            breadth = direction[:, :n].mean(1)
            hit = genericity(breadth, hold)
            print(
                "shuffled" if scramble else "aligned",
                model,
                "direction",
                int(hit.sum()),
                "parent",
                int(rank.sum()),
                "hard",
                int(hard.sum()),
                flush=True,
            )
            if n == 5:
                prior = rank, hard
            if n == 14:
                print(
                    "gains and losses",
                    [
                        (int((c & ~p).sum()), int((p & ~c).sum()))
                        for c, p in zip((rank, hard), prior)
                    ],
                    flush=True,
                )
                subset = feat[:, :, [*range(12), 16, 21]]
                w = metric(subset[: len(tr)], 14)
                print(
                    "without matched products",
                    int(score(subset[len(tr) : len(tr) + len(hold)], w).sum()),
                    int(score(subset[-len(hold) :], w).sum()),
                    flush=True,
                )
            if not scramble and final:
                out = root / "relations" / ("model-" + model + ".json")
                out.write_text(
                    json.dumps(
                        dict(
                            weights=weights.tolist(), breadth=breadth.round(8).tolist()
                        )
                    )
                )
        if not final and not scramble:
            print(
                "direction by channel",
                genericity(direction, hold).sum(0).tolist(),
                flush=True,
            )


if __name__ == "__main__":
    s = Space(ROOT)
    run(ROOT, s, partition(sys.argv[1], s), "--final" in sys.argv)
