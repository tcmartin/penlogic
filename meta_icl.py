"""Build task-local representations and score them using evidence inside each lesson."""

import json, math, os, re
from functools import lru_cache
from pathlib import Path
from collections import Counter


def inner(x, y):
    return sum(a * b for a, b in zip(x, y))


def unit(x):
    length = math.sqrt(inner(x, x)) or 1
    return [a / length for a in x]


def normal(v):
    m = sum(v) / len(v)
    centered = [x - m for x in v]
    sd = math.sqrt(inner(centered, centered) / len(v))
    return [x / max(1e-8, sd) for x in centered]


def inputs(rows):
    """Enumerate a fresh family of distances for the observed data type."""
    n = len(rows)
    if all(isinstance(x, str) for x in rows):
        rows = [x.lower().strip() for x in rows]
        if not all(0 < len(x) <= 180 for x in rows):
            raise ValueError
        for k in (1, 2, 3):
            bags = [set(x[i : i + k] for i in range(len(x) + 1 - k)) for x in rows]
            yield "grams" + str(k), lambda i, j: len(bags[i] & bags[j]) / max(
                1, len(bags[i] | bags[j])
            )
        for k in (1, 2, 3, 4):
            yield "prefix" + str(k), lambda i, j: float(rows[i][:k] == rows[j][:k])
            yield "suffix" + str(k), lambda i, j: float(rows[i][-k:] == rows[j][-k:])
        yield "length", lambda i, j: -abs(len(rows[i]) - len(rows[j]))
        yield "length parity", lambda i, j: float(len(rows[i]) % 2 == len(rows[j]) % 2)
        from weight_space import split
        from folded_space import Folded

        path = os.environ.get(
            "PENLOGIC_FOLD",
            str(Path(__file__).resolve().parent.parent / "fold-v2/chat.plc"),
        )
        try:
            model = word_model(path)
            if all(model.ids(split(x)) for x in rows):
                v = [model.pooled(split(x)) for x in rows]
                yield "semantic", lambda i, j: inner(v[i], v[j])
                if model.metric and all(x in model.index for x in rows):
                    yield "graph", lambda i, j: model.score(
                        rows[i], rows[j]
                    ) + model.score(rows[j], rows[i])
        except OSError:
            pass
        rows = [x.split() for x in rows]
    if not all(isinstance(r, list) and 1 <= len(r) <= 128 for r in rows):
        raise ValueError
    if len({len(r) for r in rows}) != 1:
        return
    d = len(rows[0])
    if d <= 16:
        for k in range(d):
            yield f"column {k}", lambda i, j: float(rows[i][k] == rows[j][k])
        yield "matches", lambda i, j: sum(a == b for a, b in zip(rows[i], rows[j]))
    if not all(type(x) in (float, int) and abs(x) < 1e12 for r in rows for x in r):
        return
    if d <= 8:
        for k in range(d):
            yield f"axis {k}", lambda i, j: -abs(rows[i][k] - rows[j][k])
        for k in range(d):
            for h in range(k):
                yield f"order {h} {k}", lambda i, j: float(
                    (rows[i][k] > rows[i][h]) == (rows[j][k] > rows[j][h])
                )
    # Fit scales only to observed examples.
    cols = list(zip(*rows))
    center = [sum(c[:-1]) / (n - 1) for c in cols]
    scale = [
        math.sqrt(sum((x - m) ** 2 for x in c[:-1]) / (n - 1)) or 1
        for c, m in zip(cols, center)
    ]
    standardized = [[(v - m) / s for v, m, s in zip(r, center, scale)] for r in rows]
    for name, v in [("raw", rows), ("scaled", standardized)]:
        norms = [unit(x) for x in v]
        yield name + " cosine", lambda i, j: inner(norms[i], norms[j])
        yield name + " distance", lambda i, j: -math.dist(v[i], v[j])
        yield name + " absolute", lambda i, j: -sum(
            abs(a - b) for a, b in zip(v[i], v[j])
        )


@lru_cache(2)
def word_model(path):
    from folded_space import Folded

    return Folded(path)


def views(rows, y, k):
    n = len(y)
    buckets = [[i for i, label in enumerate(y) if label == c] for c in range(k)]
    seen = set()
    for name, metric in inputs(rows):
        m = [[0.0] * (n + 1) for _ in rows]
        for i in range(1, n + 1):
            for j in range(i):
                m[i][j] = m[j][i] = metric(i, j)
        flat = [m[i][j] for i in range(n) for j in range(i)]
        lo, hi = min(flat), max(flat)
        if lo == hi:
            continue
        key = tuple(flat + m[-1][:-1])
        if key in seen:
            continue
        seen.add(key)
        gaps = []
        wins = []
        separation = []
        for i, row in enumerate(m):
            groups = [[row[t] for t in group if i != t] for group in buckets]
            if not all(groups):
                continue
            nearest = [max(g) for g in groups]
            mean = [sum(g) / len(g) for g in groups]
            votes = [0.55 * a + 0.45 * b for a, b in zip(nearest, mean)]
            if i < n:
                gap = votes[y[i]] - max(v for c, v in enumerate(votes) if c != y[i])
                gaps.append(gap / (hi - lo))
                wins.append((gap > 0) + 0.5 * (gap == 0))
                separation.append(normal(mean)[y[i]])
            else:
                if not gaps:
                    break
                rank = sorted(votes, reverse=True)
                if rank[0] == rank[-1]:
                    break
                avg = sum(gaps) / len(gaps)
                acc = sum(wins) / len(wins)
                sep = sum(separation) / len(separation)
                margin = (rank[0] - rank[1]) / (hi - lo)
                closeness = (max(nearest) - lo) / (hi - lo)
                feat = [
                    acc,
                    avg,
                    sep,
                    min(gaps),
                    min(2.0, margin),
                    min(2.0, closeness),
                    1.0 / k,
                    n / 32,
                    acc * margin,
                    avg * sep,
                ]
                yield name, [max(-3.0, min(3.0, v)) for v in feat], normal(votes)


def quality(f, w):
    if "hidden" not in w:
        return inner(f, w["linear"])
    return inner(
        [math.tanh(inner(f, a) + b) for a, b in zip(w["hidden"], w["bias"])], w["out"]
    )


def classify(pairs, query, w):
    labels = list(dict.fromkeys(y for x, y in pairs))
    if not 2 <= len(labels) <= 12 or not 4 <= len(pairs) <= 48:
        raise ValueError
    for x, y in pairs:
        if x == query:
            return y
    rows = [x for x, _ in pairs] + [query]
    y = [labels.index(v) for _, v in pairs]
    feats = list(views(rows, y, len(labels)))
    if not feats:
        return
    scores = [quality(f, w) for _, f, v in feats]
    weights = [math.exp(s - max(scores)) for s in scores]
    votes = [inner(weights, col) for col in zip(*(v for _, f, v in feats))]
    if votes.count(max(votes)) == 1:
        return labels[votes.index(max(votes))]


def valid(x):
    if isinstance(x, str):
        return 0 < len(x.strip()) <= 180
    return (
        isinstance(x, list)
        and 1 <= len(x) <= 128
        and all(type(v) in (float, int) and abs(v) < 1.0e12 for v in x)
    )


def shape(x):
    return len(x) if isinstance(x, list) else 0


def merge(prior, raw):
    data = json.loads(raw)
    if not isinstance(data, list) or not 1 <= len(data) <= 48:
        raise ValueError
    rows = list(prior)
    for p in data:
        if not isinstance(p, list) or len(p) != 2:
            raise ValueError
        x, y = p
        if (
            not valid(x)
            or not isinstance(y, str)
            or not 1 <= len(y.strip()) <= 60
            or (rows and shape(x) != shape(rows[0][0]))
        ):
            raise ValueError
        if any(t == x and l != y for t, l in rows):
            raise ValueError
        if p not in rows:
            rows.append(p)
    if len(rows) > 48 or len({l for x, l in rows}) > 12:
        raise ValueError
    return rows


COMMAND = re.compile(r"/(study|predict|request) ([a-z0-9_-]{1,40}) (.+)", re.S)


def handle(messages, text):
    m = COMMAND.fullmatch(text)
    if not m:
        return
    pairs = []
    for item in messages[:-1]:
        if item.get("role") != "user" or not isinstance(item.get("content"), str):
            continue
        old = COMMAND.fullmatch(item["content"].strip())
        if old and old[1] == "study" and old[2] == m[2]:
            try:
                pairs = merge(pairs, old[3])
            except (ValueError, RecursionError, OverflowError):
                pass
    try:
        if m[1] == "study":
            pairs = merge(pairs, m[3])
            return f"Stored {len(pairs)} examples for {m[2]}."
        request = json.loads(m[3])
        if len(set(y for x, y in pairs)) < 2:
            raise ValueError
        if m[1] == "request":
            if not isinstance(request, dict) or "query" not in request:
                raise ValueError
            query = request["query"]
        else:
            query = request
        if not valid(query) or not pairs or shape(query) != shape(pairs[0][0]):
            raise ValueError
        if min(Counter(y for x, y in pairs).values()) < 2:
            raise ValueError
        selector = os.getenv("PENLOGIC_SELECTOR", "fixed")
        config = json.loads(Path(__file__).with_name("selectors.json").read_text())
        if m[1] == "request":
            from ask_example import choose

            pool = request.get("pool")
            if (
                not isinstance(pool, list)
                or not 2 <= len(pool) <= 24
                or not all(valid(x) and shape(x) == shape(query) for x in pool)
            ):
                raise ValueError
            pool = [x for x in pool if all(x != t for t, y in pairs) and x != query]
            if not pool:
                return "No new examples in this pool."
            policy = (
                config["acquisition"]
                if os.getenv("PENLOGIC_ACQUISITION") == "learned"
                else [1, 0, 0, 0, 0, 0]
            )
            idx = choose(pairs, query, pool, policy)
            return "What label should I use for " + json.dumps(pool[idx]) + "?"
        if selector == "binding":
            from binding import predict

            return predict(pairs, query) or "No clear prediction."
        if selector not in ("fixed", "equal", "neural", "linear", "cross"):
            raise KeyError
        weights = config[selector]
        return classify(pairs, query, weights) or "No clear prediction."
    except (ValueError, RecursionError, OverflowError):
        return "Use matching text or numeric inputs, one label per input and at least two examples per label. Earlier examples are unchanged."
    except (OSError, KeyError):
        return "Unknown selector or missing selector weights."
