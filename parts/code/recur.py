"""Integer-sequence tasks: f(n) defined by a linear recurrence.

For a task with one int parameter and int outputs, try
    f(n) = c1*f(n-1) + ... + ck*f(n-k) + d,   f(0..k-1) = given seeds
with small integer coefficients, simplest first. Also tries offset seeds
(sequence starting at n=1). Emits a loop-based Python function.
"""
import itertools


def _run(coefs, d, seeds, n, start):
    k = len(coefs)
    if n < start:
        return None
    idx = n - start
    vals = list(seeds)
    if idx < k:
        return vals[idx]
    for _ in range(idx - k + 1):
        nxt = d + sum(c * v for c, v in zip(coefs, vals[-k:][::-1]))
        if abs(nxt) > 10 ** 40:
            return None
        vals.append(nxt)
    return vals[-1]


def search(examples, max_n=2000):
    if not examples or not all(len(e.args) == 1 and type(e.args[0]) is int and type(e.out) is int
                               for e in examples):
        return []
    ns = [e.args[0] for e in examples]
    if min(ns) < 0 or max(ns) > max_n:
        return []
    found = []
    coef_vals = [1, 2, -1, 3]
    seed_vals = [0, 1, 2, 3, 4]
    for k in (1, 2, 3, 4):
        cv = coef_vals if k <= 2 else [0, 1]
        for coefs in itertools.product([0] + cv if k <= 2 else [0, 1], repeat=k):
            if coefs[-1] == 0:
                continue
            for d in (0, 1):
                for seeds in itertools.product(seed_vals, repeat=k):
                    for start in (0, 1):
                        if all(_run(coefs, d, seeds, e.args[0], start) == e.out for e in examples):
                            complexity = k + sum(1 for c in coefs if c) + d + sum(1 for s in seeds if s) * 0.5 + start
                            found.append((complexity, coefs, d, seeds, start))
        if len(found) > 50:
            break
    found.sort()
    return found[:5]


def render(name, param, sol):
    _, coefs, d, seeds, start = sol
    k = len(coefs)
    seed_list = ", ".join(map(str, seeds))
    terms = " + ".join(f"{c} * vals[-{i + 1}]" for i, c in enumerate(coefs) if c)
    if d:
        terms = f"{terms} + {d}"
    return (f"    vals = [{seed_list}]\n"
            f"    idx = {param} - {start}\n"
            f"    while len(vals) <= idx:\n"
            f"        vals.append({terms})\n"
            f"    return vals[idx]\n")
