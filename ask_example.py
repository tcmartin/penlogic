"""Estimate which unlabeled example could help answer a particular question."""

import math
from meta_icl import views, inputs, quality, inner


def evidence(rows, y, goal, pool):
    k = len(set(y))
    n = len(y)
    local = {key: (feat, vote) for key, feat, vote in views(rows + [goal], y, k)}
    if not local:
        return [[0.0] * 6 for x in pool]
    weight = {key: math.exp(f[0] * 8) for key, (f, v) in local.items()}
    norm = sum(weight.values())
    result = [[0.0] * 6 for x in pool]
    for key, measure in inputs(rows + [goal] + pool):
        if key not in local:
            continue
        w = weight[key] / norm

        def ranking(a, others):
            values = [measure(a, j) for j in others]
            lo, hi = min(values), max(values)
            return (
                [(v - lo) / (hi - lo) for v in values]
                if hi > lo
                else [0.0] * len(values)
            )

        pos = list(range(n + 1, n + 1 + len(pool)))
        near = ranking(n, pos)
        for r, i in enumerate(pos):
            vec = ranking(i, list(range(n)) + [n] + pos[:r] + pos[r + 1 :])
            support = max(vec[:n])
            density = sum(vec[n + 1 :]) / max(1, len(pool) - 1)
            f = [
                near[r],
                vec[n],
                support,
                density,
                near[r] * support,
                near[r] * density,
            ]
            for j, v in enumerate(f):
                result[r][j] += w * v
    return result


def choose(pairs, goal, pool, policy):
    labels = list(dict.fromkeys(y for x, y in pairs))
    f = evidence([x for x, y in pairs], [labels.index(y) for x, y in pairs], goal, pool)
    return max(range(len(f)), key=lambda i: inner(f[i], policy))
