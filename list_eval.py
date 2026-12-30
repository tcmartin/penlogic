"""Custom cross-task split. Only the first eight pairs are visible to synthesis."""

import json, random, sys, ast
from pathlib import Path

ids = list(range(2, 251))
random.Random(101).shuffle(ids)
TRAIN = sorted([1] + ids[:149])
TEST = sorted(ids[149:])


def examples(root, i):
    rows = json.loads((root / f"c{i:03d}.json").read_text())["examples"]
    return [
        (tuple(ast.literal_eval(r["input"])), tuple(ast.literal_eval(r["target"])))
        for r in rows
    ]


from induction import induce, run, lift
import time, hashlib


def assess(root, ids, extra=(), depth=6):
    results = []
    start = time.monotonic()
    for i in ids:
        data = examples(root, i)
        assert len(data) == 32 and all(
            type(v) == int and 0 <= v < 10000 for x, y in data for v in x + y
        )
        demos = data[:8]
        test = data[8:]
        program, work = induce(demos, depth, extra)
        if program:
            assert all(run(program, x) == y for x, y in demos)
        correct = sum(run(program, x) == y for x, y in test)
        results.append(
            dict(
                task=i,
                program=program,
                work=work,
                n=len(test),
                correct=correct,
                perfect=correct == len(test),
            )
        )
    print(
        "tasks",
        len(ids),
        "fit",
        sum(bool(r["program"]) for r in results),
        "perfect",
        sum(r["perfect"] for r in results),
        "correct",
        sum(r["correct"] for r in results),
        "of",
        sum(r["n"] for r in results),
        "work",
        sum(r["work"] for r in results),
        "seconds",
        round(time.monotonic() - start, 3),
        flush=True,
    )
    return results


def scramble(templates):
    rng = random.Random(311)
    control = []
    for t in templates:
        parts = list(t)
        rng.shuffle(parts)
        if tuple(parts) == t:
            parts = parts[1:] + parts[:1]
        control.append(tuple(parts))
    return control


def compare(root, ids, templates):
    results = {}
    for name, depth, extra in [
        ("single", 1, ()),
        ("single_reuse", 1, templates),
        ("short", 2, ()),
        ("scrambled", 2, scramble(templates)),
        ("short_reuse", 2, templates),
        ("deep", 6, ()),
        ("deep_reuse", 6, templates),
    ]:
        print(name, end=" ", flush=True)
        results[name] = assess(root, ids, extra, depth)
    for mode in ["single", "short", "deep"]:
        pairs = list(zip(results[mode], results[mode + "_reuse"]))
        print(
            mode,
            "gains",
            [a["task"] for a, b in pairs if b["perfect"] and not a["perfect"]],
            "losses",
            [a["task"] for a, b in pairs if a["perfect"] and not b["perfect"]],
        )
    return results


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for f in [Path(__file__), Path(__file__).with_name("induction.py")]:
        print(f.name, hashlib.sha256(f.read_bytes()).hexdigest())
    if "--dev" in sys.argv:
        dev = TRAIN[:100]
        target = TRAIN[100:]
    else:
        dev = TRAIN
        target = TEST
    print("fit library", end=" ")
    results = assess(root, dev)
    pool = [r["program"] for r in results if r["perfect"]]
    templates = lift(pool)
    print("templates", len(templates))
    assert not set(dev) & set(target)
    scores = compare(root, target, templates)
    if "--dev" not in sys.argv:
        Path("discovery.json").write_text(
            json.dumps(dict(templates=templates, results=scores), indent=1) + "\n"
        )
