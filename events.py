"""Use symbolic event roles and a small graph of related verbs to update a story."""

import argparse, json, re, sqlite3, sys
from pathlib import Path
from functools import lru_cache
from stories import answer, parse
from roles import transfer, lookup
from wording import canonical, frame

ROOT = Path(__file__).parent
RULES = json.loads((ROOT / "verbs.json").read_text())
FRAMES = {
    (n, tuple(words)): op
    for n, words, op in json.loads((ROOT / "frames.json").read_text())
}
SEEDS = {
    "move": "went moved ran travelled drove walked".split(),
    "stay": "pointed referred looked spoke listened waved".split(),
}

QUERIES = json.loads((ROOT / "roles.json").read_text())


@lru_cache(None)
def graph():
    return json.loads((ROOT / "neighbors.json").read_text())


def decision(verb, feedback, models):
    labels = {v: c for c, words in SEEDS.items() for v in words}
    labels.update(feedback)
    if verb in labels:
        return labels[verb]
    scores = []
    for name in models:
        neighbors = graph()[name].get(verb, [])
        if not neighbors:
            continue

        def score(label):
            positions = [
                i + 1 for i, v in enumerate(neighbors) if labels.get(v) == label
            ]
            return sum(1 / (4 + i) for i in positions[:3])

        scores.append(score("move") - score("stay"))
    return "stay" if sum(scores) < 0 else "move"


def reason(text, feedback=None, models=("Qwen4", "Muse"), roles=True):
    parts = re.split(r"(?<=\.)\s+|\n+", text.strip())
    lines = []
    exchanges = []
    local = dict(RULES)
    unknown = set()
    for raw in parts[:-1]:
        line = canonical(raw)
        triple = transfer(line) if roles else None
        if triple:
            exchanges.append(triple)
            giver, item, recipient = triple
            line = f"{giver} gave the {item} to {recipient}."
        _, _, verb, args = parse(line)
        if verb not in RULES and verb != "is":
            op = FRAMES.get(frame(line))
            if op == "move":
                unknown.add(verb)
                local[verb] = decision(verb, feedback or {}, models)
            elif op:
                local[verb] = op
        lines.append(line)
    named = lookup(exchanges, parts[-1], QUERIES)
    if named:
        return named, unknown
    return answer(lines, parts[-1], local) or "Unknown", unknown


def teach(text, target, feedback):
    # Only infer a label when a single intervention explains the answer uniquely.
    _, words = reason(text, feedback)
    candidates = []
    for verb in words:
        success = [
            op
            for op in ("stay", "move")
            if reason(text, {**feedback, verb: op})[0] == target
        ]
        if len(success) == 1:
            candidates.append((verb, success[0]))
    if len(candidates) != 1:
        raise ValueError("The answer does not uniquely identify an action")
    return candidates[0]


def interact(db, text, target=None):
    with db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE TABLE IF NOT EXISTS lessons (story TEXT PRIMARY KEY, target TEXT, verb TEXT, action TEXT)"
        )
        lessons = db.execute("SELECT * FROM lessons").fetchall()
        feedback = {v: op for _, _, v, op in lessons}
        guess = reason(text, feedback)[0]
        if target is None:
            return {"prediction": guess}
        verb, op = teach(text, target, feedback)
        updated = {**feedback, verb: op}
        if any(reason(s, updated)[0] != y for s, y, _, _ in lessons):
            raise ValueError("Conflicts with an earlier lesson")
        db.execute(
            "INSERT OR REPLACE INTO lessons VALUES (?,?,?,?)", (text, target, verb, op)
        )
        return {
            "prediction": guess,
            "learned": {verb: op},
            "revised": reason(text, updated)[0],
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--answer")
    p.add_argument("--db", default="feedback.sqlite")
    args = p.parse_args()
    db = sqlite3.connect(args.db)
    try:
        print(json.dumps(interact(db, sys.stdin.read().strip(), args.answer)))
    finally:
        db.close()
