from events import reason, QUERIES
from roles import train, transfer
from language_eval import rows, TRAIN, UNSEEN
from pathlib import Path
from collections import Counter
import sys, json


def invert(line):
    e = transfer(line)
    if not e:
        return line
    giver, obj, recipient = e
    return f"{recipient} received the {obj} from {giver}."


if __name__ == "__main__":
    root = Path(sys.argv[1])
    assert json.loads(json.dumps(train(root))) == QUERIES
    for task in [5] + TRAIN + UNSEEN:
        results = Counter()
        for lines, q, y in rows(root, task, "test"):
            prompts = {"normal": lines}
            if task == 5:
                prompts["reversed_grammar"] = list(map(invert, lines))
            for k, s in prompts.items():
                out = reason(" ".join([*s, q]))[0]
                results[k] += sorted(out.split(",")) == sorted(y.split(","))
            results["total"] += 1
        assert results["total"] == 1000
        print(task, dict(results), flush=True)
