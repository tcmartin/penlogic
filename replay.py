"""Replay PenLogic on the pinned upstream BBH files. No inference or network calls."""

import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
import solve


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def normalized(s):
    return (
        " ".join(s.lower().split())
        if not set(s) <= set("[]{}()<> ")
        else s.replace(" ", "")
    )


def inputs(path):
    for file in sorted(path.glob("*.json")):
        unique = {}
        for row in json.loads(file.read_text())["examples"]:
            unique.setdefault(row["input"], row["target"])
        questions = list(unique.items())
        random.Random("bbh-" + file.stem).shuffle(questions)
        for i, (q, y) in enumerate(questions[10:50], 10):
            yield file.stem, i, q, y


def predict(q, lex=solve.COMBINED):
    try:
        return solve.answer(q, lex)
    except (ValueError, IndexError, KeyError, SyntaxError, StopIteration):
        return ""


def replay(path):
    ref = json.loads(Path(__file__).with_name("baseline.json").read_text())
    counts = Counter()
    for task, i, q, y in inputs(path):
        key = f"{task}/{i}"
        row = ref.pop(key)
        if digest(q) != row["input"] or digest(y) != row["target"]:
            raise ValueError(f"Wrong data at {key}")
        a = predict(q)
        good = normalized(a) == normalized(y)
        model = row["ok"]
        counts.update(
            total=1,
            correct=good,
            manual=normalized(predict(q, solve.MANUAL)) == normalized(y),
            model=model,
            abstained=not a,
            won=good and not model,
            lost=model and not good,
            ties=good == model,
            capped=row["capped"],
            capped_wrong=row["capped"] and not model,
        )
        if task.startswith("tracking_shuffled"):
            changed = q.replace("Alice", "Zora").replace("Bob", "Niko")
            counts.update(
                swap_total=1,
                swap_original=good,
                swap_renamed=normalized(predict(changed)) == normalized(y),
            )
    if ref:
        raise ValueError("Missing upstream questions")
    print(json.dumps(dict(counts), indent=2))


if __name__ == "__main__":
    replay(Path(sys.argv[1]))
