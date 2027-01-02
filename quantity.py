"""Induce small exact arithmetic programs from changing quantities in one sentence frame."""

from fractions import Fraction
import re
from functools import lru_cache
from itertools import combinations

NUMBER = re.compile(r"(?<![\w.])-?\d+(?!\w|\.\d)")


def parse(x):
    x = x.lower().strip(" ?.")
    chunks = NUMBER.split(x)
    values = NUMBER.findall(x)
    if not 1 <= len(values) <= 3 or any(len(t) > 10 for t in values):
        return
    return tuple(" ".join(c.split()) for c in chunks), tuple(map(int, values))


def pending(pairs):
    first = parse(pairs[0][0])
    if not first or not any(first[0]) or len(pairs) >= max(3, len(first[1]) + 1):
        return False
    target = NUMBER.split(pairs[0][1])
    return len(target) == 2 and all(
        parse(x) and parse(x)[0] == first[0] and NUMBER.split(y) == target
        for x, y in pairs
    )


def basis(row):
    out = list(row)
    for a, b in combinations(row, 2):
        out.extend([a * b, min(a, b), max(a, b), abs(a - b)])
    return out


def solve(matrix, indices):
    # Exact elimination. An unresolved coefficient is never filled in by guessing.
    rows = [
        [Fraction(x[j]) for j in indices] + [Fraction(1), Fraction(y)]
        for x, y in matrix
    ]
    size = len(indices) + 1
    for i in range(size):
        pivot = next((j for j in range(i, len(rows)) if rows[j][i]), None)
        if pivot is None:
            return
        rows[pivot], rows[i] = rows[i], rows[pivot]
        d = rows[i][i]
        rows[i] = [v / d for v in rows[i]]
        for j, r in enumerate(rows):
            if j != i and r[i]:
                rows[j] = [v - r[i] * u for v, u in zip(r, rows[i])]
    if any(r[-1] for r in rows[size:]):
        return
    coeff = tuple(r[-1] for r in rows[:size])
    if all(coeff[:-1]) and all(c.denominator <= 1000 for c in coeff):
        return coeff


@lru_cache(256)
def infer(pairs):
    rows = []
    frame = None
    for x, y in pairs:
        p = parse(x)
        parts = NUMBER.split(y)
        if not p or len(parts) != 2 or len(NUMBER.search(y)[0]) > 14:
            return
        if frame is None:
            frame = (p[0], parts)
        if frame != (p[0], parts):
            return
        rows.append((basis(p[1]), int(NUMBER.search(y)[0])))
    n = len(frame[0]) - 1
    if n > 3 or len(rows) < max(3, n + 1):
        return
    # Penalize interactions. Require an extra check for fits with several terms.
    found = []
    for ids in (
        [(i,) for i in range(len(rows[0][0]))]
        + list(combinations(range(n), 2))
        + ([tuple(range(n))] if n == 3 else [])
    ):
        if len(rows) < len(ids) + 1:
            continue
        coeff = solve(rows, ids)
        if not coeff:
            continue
        cost = (
            3 * len(ids)
            + 2 * sum(i >= n for i in ids)
            + sum(c.denominator > 1 for c in coeff)
        )
        found.append((cost, ids, coeff))
    if not found:
        return
    _, ids, coeff = min(found)
    rule = ("quantity", frame[0], tuple(frame[1]), ids, coeff)
    if all(apply(rule, x) == y for x, y in pairs):
        return rule


def apply(rule, text):
    _, frame, parts, ids, coeff = rule
    p = parse(text)
    if not p or p[0] != frame:
        return
    v = basis(p[1])
    out = coeff[-1] + sum(v[i] * a for i, a in zip(ids, coeff))
    return parts[0] + str(out) + parts[1]
