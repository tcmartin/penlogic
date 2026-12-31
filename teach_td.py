"""Local, opt-in learning. Data is supplied by the owner, never by HTTP requests."""

import argparse, random, json, sqlite3, sys, re
from td_ops import episode, policy, execute, tokens
from copy import deepcopy


def prepare(case):
    x = case["start"]
    if type(x) is int:
        valid = abs(x) <= 10000
    elif type(x) is list:
        valid = 1 <= len(x) <= 32 and all(type(a) is int and abs(a) <= 10000 for a in x)
    else:
        valid = type(x) is str and 0 < len(x) <= 100
    if (
        not valid
        or not isinstance(case["steps"], list)
        or not 1 <= len(case["steps"]) <= 6
    ):
        raise ValueError("Invalid start or steps")
    phrases = []
    for p in case["steps"]:
        if type(p) != str or len(p) > 90 or not tokens(p):
            raise ValueError("Invalid step")
        nums = re.findall(r"(?<!\w)-?\d+", p)
        if len(nums) > 1 or (nums and len(nums[0]) > 5):
            raise ValueError("Only one integer per step")
        phrases.append((p, int(nums[0]) if nums else None))
    if type(case["answer"]) not in (int, str, list):
        raise ValueError("Invalid answer")
    return x, phrases, case["answer"]


def update(path, cases):
    if not cases:
        raise ValueError("Provide at least one demonstration")
    with sqlite3.connect(path) as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE TABLE IF NOT EXISTS snapshot (id INTEGER PRIMARY KEY, lessons TEXT, extra TEXT)"
        )
        entry = db.execute("SELECT lessons,extra FROM snapshot WHERE id=1").fetchone()
        history, extra = map(json.loads, entry) if entry else ([], {})
        records = history + cases
        training = [prepare(c) for c in records]
        if len(training) > 256:
            raise ValueError("This small policy supports at most 256 demonstrations")
        original = policy()
        table = deepcopy({**original, **extra})
        rng = random.Random(987)
        for step in range(1, 4001):
            x, p, y = rng.choice(training)
            episode(
                table, x, p, y, rng, rate=0.14, epsilon=0.34 if step < 2000 else 0.12
            )
            # Never rewrite bundled or previously learned features.
            for key in list(table):
                if key in original:
                    table[key] = original[key].copy()
                elif key in extra:
                    table[key] = extra[key].copy()
            if step % 50 == 0 and all(
                execute(c["start"], c["steps"], table)[0] == c["answer"]
                for c in records
            ):
                additions = {k: v for k, v in table.items() if k not in original}
                db.execute(
                    "INSERT OR REPLACE INTO snapshot VALUES(1,?,?)",
                    (json.dumps(records), json.dumps(additions)),
                )
                return {
                    "episodes": step,
                    "lessons": len(records),
                    "new_rows": len(additions) - len(extra),
                }
        raise ValueError("No consistent update. Previous policy unchanged.")


def read(path):
    from pathlib import Path

    with sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True) as db:
        return {
            **policy(),
            **json.loads(
                db.execute("SELECT extra FROM snapshot WHERE id=1").fetchone()[0]
            ),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("db")
    p.add_argument("--predict", action="store_true")
    args = p.parse_args()
    data = json.load(sys.stdin)
    if args.predict:
        table = read(args.db)
        for c in data:
            print(json.dumps(execute(c["start"], c["steps"], table)))
    else:
        print(json.dumps(update(args.db, data)))
