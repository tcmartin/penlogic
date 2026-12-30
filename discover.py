"""Read numeric demonstrations from stdin. Print inferred Python and predictions."""

import argparse
from fragments import fragmented
from learned import TEMPLATES
import contextlib, json, sys
from pathlib import Path
from induction import induce, lift, run
from list_eval import TRAIN, assess


def learn(root):
    with contextlib.redirect_stdout(sys.stderr):
        dev = assess(root, TRAIN)
    return lift([r["program"] for r in dev if r["perfect"]])


def numbers(row):
    if (
        not isinstance(row, list)
        or len(row) > 100
        or any(type(x) != int or not 0 <= x <= 999 for x in row)
    ):
        raise ValueError("Expected a list of up to 100 integers in [0,999]")
    return tuple(row)


def discover(data, templates=TEMPLATES, mode="reuse"):
    examples = [(numbers(x), numbers(y)) for x, y in data["examples"]]
    if not 2 <= len(examples) <= 32:
        raise ValueError("Provide 2 to 32 examples")
    queries = list(map(numbers, data["queries"]))
    if mode == "fragments":
        program = fragmented(examples, templates, 6)
    else:
        program, _ = induce(examples, 6, templates if mode == "reuse" else ())
    if not program:
        return {"python": None, "predictions": [None] * len(queries)}
    return {
        "python": "def transform(x):\n    x = tuple(x)\n    return list("
        + " + ".join(program)
        + ")",
        "predictions": [run(program, x) for x in queries],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=["reuse", "scratch", "fragments"], default="reuse"
    )
    parser.add_argument(
        "--refit",
        type=Path,
        help="Relearn and verify the bundled operators from a directory of BIG-bench tasks",
    )
    args = parser.parse_args()
    templates = learn(args.refit) if args.refit else TEMPLATES
    if templates != TEMPLATES:
        raise ValueError("Refit did not match bundled operators")
    result = discover(json.load(sys.stdin), templates, args.mode)
    print(json.dumps(result, indent=2))
