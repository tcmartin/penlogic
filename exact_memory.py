"""Online supervised learning by intersecting exact constraints. Standard library only."""

import argparse, json, re, sqlite3, sys
from contextlib import closing
from fractions import Fraction
from pathlib import Path


def integer(v):
    if type(v) is not int or abs(v) > 10**9:
        raise ValueError("Expected a bounded integer")
    return v


def name(s):
    if not isinstance(s, str) or not re.fullmatch(r"[\w][-\w ]{0,55}", s):
        raise ValueError("Invalid name")
    return s


def number(q):
    return q.numerator if q.denominator == 1 else str(q)


def minus(x, y, f):
    for k, v in y.items():
        x[k] = x.get(k, 0) - v * f
        if not x[k]:
            del x[k]


class Basis:
    def __init__(self, rows=()):
        self.rows = dict(rows)

    def reduce(self, features):
        x = {k: Fraction(v) for k, v in features.items() if v}
        known = Fraction(0)
        while x:
            p = min(x)
            if p not in self.rows:
                break
            row, y = self.rows[p]
            c = x[p]
            minus(x, row, c)
            known += c * y
        return x, known

    def learn(self, features, answer):
        x, known = self.reduce(features)
        residual = integer(answer) - known
        if not x:
            if residual:
                raise ValueError("Conflicting observation. Batch rolled back.")
            return None
        pivot = min(x)
        scale = x[pivot]
        self.rows[pivot] = ({k: v / scale for k, v in x.items()}, residual / scale)
        return pivot

    def predict(self, features):
        x, y = self.reduce(features)
        return None if x else y


def vector(v):
    if not isinstance(v, list) or not 1 <= len(v) <= 100:
        raise ValueError("Expected 1 to 100 values")
    return [integer(x) for x in v]


def matrix(g):
    if not isinstance(g, list) or not 1 <= len(g) <= 30:
        raise ValueError("Expected a grid")
    a = [vector(r) for r in g]
    if len(a[0]) > 30 or any(len(r) != len(a[0]) for r in a):
        raise ValueError("Expected a rectangular grid")
    return a


def scope(c):
    if not isinstance(c, dict):
        raise ValueError("Expected a record")
    kind = c.get("kind", "items")
    if kind not in ("items", "sequence", "stencil"):
        raise ValueError("Unknown learner")
    return kind + ":" + name(c.get("name", "default"))


def basket(c):
    items = c.get("input")
    if isinstance(items, str):
        terms = items.split("+")
        if len(terms) > 100:
            raise ValueError("Too many terms")
        counts = {}
        for t in terms:
            m = re.fullmatch(r"(-?\d{1,9})\s+(.+)", t.strip())
            if not m:
                raise ValueError("Use quantities such as 2 tea + 1 cake")
            k = name(m[2])
            counts[k] = counts.get(k, 0) + int(m[1])
        items = counts
    if not isinstance(items, dict) or len(items) > 100:
        raise ValueError("Expected item counts")
    return {name(k): integer(v) for k, v in items.items()}


def apply(b, c, teach=False):
    kind = scope(c).split(":")[0]
    if teach and "answer" not in c:
        raise ValueError("Missing answer")
    y = c.get("answer")

    def emit(f, t):
        if teach:
            b.learn(f, t)
            return Fraction(t)
        return b.predict(f)

    if kind == "items":
        pred = emit(basket(c), y)
        return None if pred is None else number(pred)
    if kind == "sequence":
        x = vector(c.get("input"))
        if teach and len(vector(y)) != len(x):
            raise ValueError("Lengths differ")
        prev = 0
        out = []
        for i, v in enumerate(x):
            left = x[i - 1] if i else 0
            row = dict(
                bias=1,
                value=v,
                index=i,
                previous=prev,
                left=left,
                square=v * v,
                product=v * left,
                weighted=v * i,
                length=len(x),
            )
            prev = emit(row, y[i] if teach else None)
            if prev is None:
                return None
            out.append(number(prev))
        return out
    g = matrix(c.get("input"))
    h, w = len(g), len(g[0])
    if teach:
        t = matrix(y)
        if (len(t), len(t[0])) != (h, w):
            raise ValueError("Grid dimensions differ")
    out = []
    for i in range(h):
        row = []
        for j in range(w):
            f = {"bias": 1}
            for a in (-1, 0, 1):
                for d in (-1, 0, 1):
                    if 0 <= i + a < h and 0 <= j + d < w:
                        f[f"{a},{d}"] = g[i + a][j + d]
            pred = emit(f, y[i][j] if teach else None)
            if pred is None:
                return None
            row.append(number(pred))
        out.append(row)
    return out


def load(db, key):
    rows = {}
    for p, data in db.execute(
        "SELECT pivot,data FROM constraints_v1 WHERE scope=?", (key,)
    ):
        f, y = json.loads(data)
        rows[p] = ({k: Fraction(v) for k, v in f.items()}, Fraction(y))
    return Basis(rows)


def teach(path, cases):
    if not isinstance(cases, list) or not 1 <= len(cases) <= 1000:
        raise ValueError("Use a nonempty list of up to 1000 records")
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE TABLE IF NOT EXISTS constraints_v1(scope TEXT,pivot TEXT,data TEXT, PRIMARY KEY(scope,pivot))"
        )
        bykey = {}
        for c in cases:
            key = scope(c)
            if key not in bykey:
                bykey[key] = load(db, key)
            b = bykey[key]
            old = set(b.rows)
            apply(b, c, True)
            for p in sorted(b.rows.keys() - old):
                f, y = b.rows[p]
                data = json.dumps(
                    [{k: str(v) for k, v in f.items()}, str(y)], sort_keys=True
                )
                db.execute("INSERT INTO constraints_v1 VALUES(?,?,?)", (key, p, data))
        return dict(lessons=len(cases), new_constraints=db.total_changes)


def read(path, queries):
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("BEGIN")
        models = {}
        answers = []
        for c in queries:
            key = scope(c)
            if key not in models:
                models[key] = load(db, key)
            answers.append(apply(models[key], c))
        return answers


def ask(path, pool):
    # A basis of unlabeled queries spans every item combination in this pool.
    if not isinstance(pool, list) or len(pool) > 1000:
        raise ValueError("Invalid query pool")
    selected = []
    with closing(
        sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        db.execute("BEGIN")
        models = {}
        for i, c in enumerate(pool):
            key = scope(c)
            if not key.startswith("items:"):
                raise ValueError("Use item questions")
            if key not in models:
                models[key] = load(db, key)
            b = models[key]
            row = basket(c)
            if b.predict(row) is None:
                selected.append(i)
                b.learn(row, 0)
    return selected


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["teach", "predict", "ask"])
    p.add_argument("database")
    opts = p.parse_args()
    print(
        json.dumps(
            {"teach": teach, "predict": read, "ask": ask}[opts.mode](
                opts.database, json.load(sys.stdin)
            )
        )
    )


def chat_reply(command, record):
    import os

    path = os.environ.get("PENLOGIC_EXACT_DB")
    if not path:
        return "Set PENLOGIC_EXACT_DB to a database created by exact_memory.py."
    try:
        if command == "/ask":
            return json.dumps({"label_these_indices": ask(path, record)})
        answer = read(path, [record])[0]
        return json.dumps(answer) if answer is not None else "More examples needed."
    except sqlite3.Error:
        return "I couldn't read the local lesson database."
