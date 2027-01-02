"""Matched three-way lessons on data excluded from selector training. Rows can recur across lessons."""

from pathlib import Path
from collections import defaultdict
import csv, gzip, sys, random, json, math
from meta_icl import views, quality, inner


def sets(data, folder, archive):
    for name in ("iris", "wine_data", "digits"):
        d = defaultdict(list)
        if name == "digits":
            f = gzip.open(data / "digits.csv.gz", "rt")
        else:
            f = open(data / (name + ".csv"))
            next(f)
        with f:
            for row in csv.reader(f):
                d[row[-1]].append(list(map(float, row[:-1])))
        yield name, list(d.values())
    d = defaultdict(list)
    for word, answers in json.loads((folder / "reading/train.json").read_text()):
        d[answers[0][-1]].append(word)
    yield "ending sound", [
        items for key, items in sorted(d.items()) if len(items) >= 500
    ]
    from weight_space import ROOT, Space
    from episode_fit import groups

    s = Space(ROOT)
    words = list(s.index)
    yield "noun groups", [[words[i] for i in g] for g in groups(archive, s)[1::2]]


def main(data, folder, archive):
    models = json.loads((folder / "selectors.json").read_text())
    print("order", list(models), flush=True)
    total = [0] * len(models)
    for name, groups in sets(data, folder, archive):
        rng = random.Random(465)
        hits = [0] * len(models)
        for i in range(180):
            n = 2 + i % 3
            blocks = [rng.sample(g, n + 1) for g in rng.sample(groups, 3)]
            t = rng.randrange(3)
            rows = [x for block in blocks for x in block[:n]] + [blocks[t][-1]]
            features = list(views(rows, [c for c in range(3) for _ in range(n)], 3))
            for j, weights in enumerate(models.values()):
                if not features:
                    continue
                scores = [quality(f, weights) for _, f, v in features]
                prob = [math.exp(z - max(scores)) for z in scores]
                votes = [inner(prob, col) for col in zip(*(v for _, f, v in features))]
                if votes[t] == max(votes) and votes.count(max(votes)) == 1:
                    hits[j] += 1
        print(name, hits, "of 180", flush=True)
        total = [a + b for a, b in zip(total, hits)]
    print("total", total, "of 900", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
