"""Run the follow-up solver on a story or an ARC JSON task."""

from pathlib import Path
import re, sys, json
from wording import adapt, canonical
from grids import solve_task


def story(text):
    root = Path(__file__).parent
    rules = json.loads((root / "verbs.json").read_text())
    frames = {
        (n, tuple(words)): op
        for n, words, op in json.loads((root / "frames.json").read_text())
    }
    parts = re.split(r"(?<=\.)\s+|\n+", text.strip())
    return (
        adapt([canonical(s) for s in parts[:-1]], parts[-1], rules, frames) or "Unknown"
    )


if __name__ == "__main__":
    text = sys.stdin.read()
    if "--grid" in sys.argv:
        task = json.loads(text)
        pairs = [(r["input"], r["output"]) for r in task["train"]]
        print(json.dumps(solve_task(pairs, [r["input"] for r in task["test"]])))
    else:
        print(story(text))
