"""Fit verb actions using questions and answers only. No gold supporting facts."""

import json, sys, hashlib
from pathlib import Path
from stories import answer, parse

TRAIN = [1, 2, 3, 6, 7, 8, 9, 10]
UNSEEN = [11, 12, 13, 14]


def rows(root, i, split):
    (path,) = root.glob(f"qa{i}_*_{split}.txt")
    lines = []
    for raw in path.read_text().splitlines():
        n, s = raw.split(" ", 1)
        if n == "1":
            lines = []
        if "\t" in s:
            q, y, *_ = s.split("\t")
            yield tuple(lines), q.strip(), y
        else:
            lines.append(s)


def same(a, y):
    return sorted(a.split(",")) == sorted(y.split(","))


def score(data, rules, **kw):
    return sum(same(answer(lines, q, rules, **kw), y) for lines, q, y in data)


def learn(root):
    # Coordinate search. Fit location verbs first, then inventory changes.
    rules = {}
    for tasks, ops in [([1], ["move"]), ([7, 8], ["take", "drop", "give"])]:
        data = [r for t in tasks for r in rows(root, t, "train")]
        verbs = sorted(
            {parse(line)[2] for lines, _, _ in data for line in lines} - rules.keys()
        )
        print("before", tasks, score(data, rules), len(data))
        for _ in range(3):
            changed = False
            for verb in verbs:
                part = [r for r in data if any(parse(s)[2] == verb for s in r[0])]
                best = score(part, rules)
                for op in ops:
                    new = score(part, {**rules, verb: op})
                    if new > best:
                        rules[verb] = op
                        best = new
                        changed = True
            if not changed:
                break
        print("after", tasks, score(data, rules), len(data))
    return rules


def evaluate(root, split, rules):
    for i in TRAIN + (UNSEEN if split == "test" else []):
        data = list(rows(root, i, split))
        assert len(data) == 1000
        full = score(data, rules)
        print(
            i,
            len(data),
            full,
            *[
                score(data, rules, **{flag: False})
                for flag in ("coref", "groups", "clock")
            ],
            score(data, {}),
            flush=True,
        )
        if split == "train" and full < 1000:
            print(
                next(
                    (ls[-3:], q, y, answer(ls, q, rules))
                    for ls, q, y in data
                    if not same(answer(ls, q, rules), y)
                )
            )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    model = Path(__file__).with_name("verbs.json")
    if "--fit" in sys.argv:
        rules = learn(root)
        print(rules)
        model.write_text(json.dumps(rules, sort_keys=True, indent=2) + "\n")
        evaluate(root, "train", rules)
    else:
        for f in [Path(__file__), Path(__file__).with_name("stories.py"), model]:
            print(f.name, hashlib.sha256(f.read_bytes()).hexdigest())
        print("task n full no_coref no_groups no_clock no_learned_verbs")
        evaluate(root, "test", json.loads(model.read_text()))
