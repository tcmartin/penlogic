"""Fit exact integer recurrences using sparse linear constraints."""

from fractions import Fraction
from itertools import combinations

TERMS = (
    "value",
    "previous_output",
    "previous_input",
    "index",
    "1",
    "first",
    "length",
    "value*index",
    "value*value",
    "value*previous_input",
)


def features(x, i, prev):
    v = x[i]
    left = x[i - 1] if i else 0
    return v, prev, left, i, 1, x[0], len(x), v * i, v * v, v * left


def solve(rows, cols):
    # Incremental elimination over rationals. Reject ambiguous or noninteger fits.
    pivots = {}
    for values, y in rows:
        r = [Fraction(values[c]) for c in cols] + [Fraction(y)]
        for j in range(len(cols)):
            if not r[j]:
                continue
            if j not in pivots:
                pivots[j] = [v / r[j] for v in r]
                break
            r = [a - r[j] * b for a, b in zip(r, pivots[j])]
        else:
            if r[-1]:
                return
        if len(pivots) == len(cols):
            break
    if len(pivots) != len(cols):
        return
    coefs = {}
    for j in reversed(range(len(cols))):
        v = pivots[j][-1] - sum(pivots[j][k] * c for k, c in coefs.items())
        if v.denominator != 1 or not 0 < abs(v) <= 100:
            return
        coefs[j] = int(v)
    rule = tuple((cols[j], coefs[j]) for j in sorted(coefs))
    if all(sum(f[i] * a for i, a in rule) == y for f, y in rows):
        return rule


def learn(pairs):
    if any(len(x) != len(y) for x, y in pairs):
        return
    rows = [
        (features(x, i, y[i - 1] if i else 0), v)
        for x, y in pairs
        for i, v in enumerate(y)
    ]
    for size in range(1, min(4, len(rows) - 1) + 1):
        for cols in combinations(range(len(TERMS)), size):
            rule = solve(rows, cols)
            if rule:
                return rule


def apply(rule, x):
    output = []
    for i in range(len(x)):
        f = features(x, i, output[-1] if i else 0)
        output.append(sum(f[j] * a for j, a in rule))
    return tuple(output)


def describe(rule):
    return " + ".join(f"{a}*{TERMS[j]}" for j, a in rule).replace("+ -", "- ")
