"""Frozen chat settings. Disjoint input pairs, same target programs at both sample counts."""

from strategy_eval import cases
from strategy import solve
from collections import Counter

if __name__ == "__main__":
    results = {4: Counter(), 8: Counter()}
    for pairs in cases("python", seed=28781, raw=True):
        for n, stats in results.items():
            source = solve(pairs[:n])
            if source is None:
                stats["refused"] += 1
                continue
            ns = {}
            exec(source, ns)
            assert all(ns["transform"](x) == y for x, y in pairs[:n])
            ok = all(ns["transform"](x) == y for x, y in pairs[8:])
            stats["correct" if ok else "wrong"] += 1
    for n, stats in results.items():
        assert sum(stats.values()) == 100
        print(n, dict(stats))
