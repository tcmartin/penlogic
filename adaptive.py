"""Learn list transformations incrementally. Persist only numeric observations."""

import json, sys, sqlite3, argparse

from functools import lru_cache
from fragments import fragmented
from induction import run
from learned import TEMPLATES
import recurrence


@lru_cache(maxsize=512)
def fit(pairs, extended):
    program = fragmented(pairs, TEMPLATES, 6)
    if program:
        return ("list", program)
    if extended:
        rule = recurrence.learn(pairs)
        if rule:
            return ("loop", rule)
    return None


def predict(model, x):
    if not model:
        return None
    kind, p = model
    return run(p, x) if kind == "list" else recurrence.apply(p, x)


def describe(model):
    if not model:
        return None
    kind, p = model
    return " + ".join(p) if kind == "list" else "output[i] = " + recurrence.describe(p)


class Learner:
    def __init__(self, extended=True):
        self.pairs = []
        self.model = None
        self.extended = extended

    def observe(self, x, y):
        x, y = tuple(x), tuple(y)
        if x in dict(self.pairs):
            if dict(self.pairs)[x] != y:
                raise ValueError("Conflicting label for an existing input")
            return False
        previous = self.model
        self.pairs.append((x, y))
        if len(self.pairs) >= 2 and predict(previous, x) != y:
            self.model = fit(tuple(self.pairs), self.extended)
        if self.model and not all(predict(self.model, a) == b for a, b in self.pairs):
            raise AssertionError("A candidate failed replay")
        return self.model != previous


def vector(x, output=False):
    if (
        not isinstance(x, list)
        or len(x) > 48
        or any(
            type(v) != int
            or not (-1000000 <= v <= 1000000 if output else 0 <= v <= 999)
            for v in x
        )
    ):
        raise ValueError(
            "Expected at most 48 integers, inputs 0..999, labels -1000000..1000000"
        )
    return tuple(x)


def session(db, task, events):
    learner = Learner()
    with db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE TABLE IF NOT EXISTS observations (task TEXT, input TEXT, label TEXT, UNIQUE(task,input))"
        )
        for a, b in db.execute(
            "SELECT input,label FROM observations WHERE task=? ORDER BY rowid", (task,)
        ):
            learner.observe(vector(json.loads(a)), vector(json.loads(b), True))
        replies = []
        for e in events:
            x = vector(e["input"])
            guess = predict(learner.model, x)
            row = {"input": x, "prediction": guess}
            if "answer" in e:
                y = vector(e["answer"], True)
                changed = learner.observe(x, y)
                db.execute(
                    "INSERT OR IGNORE INTO observations VALUES(?,?,?)",
                    (task, json.dumps(x), json.dumps(y)),
                )
                row.update(correct=guess == y, changed=changed)
            row.update(rule=describe(learner.model), observations=len(learner.pairs))
            replies.append(row)
    return replies


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task")
    parser.add_argument("--db", default="feedback.sqlite")
    args = parser.parse_args()
    db = sqlite3.connect(args.db)
    try:
        print(json.dumps(session(db, args.task, json.load(sys.stdin)), indent=2))
    finally:
        db.close()
