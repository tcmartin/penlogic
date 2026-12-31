"""Aggregate only. Store immutable predictions before reading the evaluation labels for scoring."""

from pathlib import Path
import sys, json, hashlib
from compose_grid import solve_task, grid


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(folder, n, out):
    files = sorted(folder.glob("*.json"))
    assert len(files) == n
    dest = out.with_suffix(".jsonl")
    if dest.exists():
        raise FileExistsError(dest)
    with dest.open("x") as w:
        for i, f in enumerate(files):
            raw = json.loads(f.read_bytes())
            examples = [(a["input"], a["output"]) for a in raw["train"]]
            queries = [q["input"] for q in raw["test"]]
            answer = [g for g, k in solve_task(examples, queries)]
            assert len(answer) == len(queries)
            print(json.dumps(answer, separators=(",", ":")), file=w, flush=True)
            if (i + 1) % 50 == 0:
                print("predicted", i + 1, flush=True)
    print("predictions", digest(dest), flush=True)
    score = 0
    for f, line in zip(files, dest.read_text().splitlines(), strict=True):
        score += json.loads(line) == [
            r["output"] for r in json.loads(f.read_bytes())["test"]
        ]
    print("exact first attempt", score, "/", n)


if __name__ == "__main__":
    for f in ["grids.py", "compose_grid.py", "blind_grids.py"]:
        print(f, digest(Path(f)))
    run(Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]))
