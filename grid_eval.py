import sys, json, time, hashlib
from pathlib import Path
from collections import Counter
from grids import solve_task, grid


def evaluate(folder, expected=400):
    files = sorted(folder.glob("*.json"))
    assert len(files) == expected
    good = Counter()
    tried = Counter()
    start = time.monotonic()
    correct = []
    for path in files:
        d = json.loads(path.read_text())
        demos = [(e["input"], e["output"]) for e in d["train"]]
        queries = [e["input"] for e in d["test"]]
        predictions = solve_task(demos, queries)
        assert len(predictions) == len(queries)
        key = predictions[0][1][0]
        tried[key] += 1
        if all(
            pred == grid(e["output"]) for (pred, _), e in zip(predictions, d["test"])
        ):
            correct.append(path.stem)
            good[key] += 1
    print(
        "solved",
        len(correct),
        "of",
        len(files),
        "seconds",
        round(time.monotonic() - start, 2),
    )
    print("attempts", tried, "solved", good)
    print(" ".join(correct))


if __name__ == "__main__":
    for path in [Path(__file__), Path(__file__).with_name("grids.py")]:
        print(path.name, hashlib.sha256(path.read_bytes()).hexdigest())
    evaluate(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv)>2 else 400)
