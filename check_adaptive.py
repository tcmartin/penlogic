"""Check the new policy separately, without changing the original golden baseline."""

import json
from collections import Counter
from pathlib import Path
import sys
import chat
from combine import plan
from td_eval import cases

HERE = Path(__file__).parent


def check():
    budgets = {
        "runtime": (
            24000,
            [
                "td_ops.py",
                "combine.py",
                "senses.py",
                "photo_features.py",
                "fit_photo.py",
            ],
        ),
        "tables": (83000, ["td_policy.json", "photo.npz", "spoken.npz"]),
    }
    ok = True
    for name, (limit, files) in budgets.items():
        size = sum((HERE / f).stat().st_size for f in files)
        print(name, size, "of", limit, "bytes")
        ok &= size <= limit
    counts = Counter()
    transitions = Counter()
    scores = Counter()
    for source, history, text, target in cases():
        m = history + [dict(role="user", content=text)]
        result, trace = plan(text, chat.replay(history), m)
        if result is None:
            scores["refusal"] += 1
        elif str(result) == str(target):
            scores["correct"] += 1
        else:
            scores["wrong"] += 1
        names = [step[0] for step in trace]
        counts.update(names)
        transitions.update(a + " -> " + b for a, b in zip(names, names[1:]))
    print("planner", dict(scores))
    print("operations", dict(counts.most_common()))
    print("distinct transitions", len(transitions))
    ok &= scores["correct"] >= 300 and not scores["wrong"]
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    sys.exit(0 if check() else 1)
