"""Create disjoint spelling partitions before training. Keep pronunciations of a spelling together."""

import hashlib, json, sys, re
from pathlib import Path


def prepare(path, dest):
    dest.mkdir()
    rows = {}
    for line in path.read_text(encoding="latin1").splitlines():
        word, variant, *labels = line.split()
        if re.fullmatch("[A-Z]{2,32}", word) and labels:
            rows.setdefault(word.lower(), []).append(labels)
    parts = [[], [], []]
    for word, labels in sorted(rows.items()):
        bucket = (
            int(hashlib.sha256(("spell-v1 " + word).encode()).hexdigest(), 16) % 100
        )
        parts[0 if bucket < 85 else 1 if bucket < 90 else 2].append((word, labels))
    for name, part in zip(["train", "dev", "test"], parts):
        (dest / (name + ".json")).write_text(json.dumps(part))
        print(name, len(part), "variants", sum(len(p) for _, p in part))
    with (dest / "read.txt").open("w") as f:
        for word, variants in parts[0]:
            print(word, *variants[0], file=f)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
