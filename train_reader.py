"""Learn which sentence supports an answer from external SciQ training passages."""

import hashlib, json, sys, re
from collections import Counter
from pathlib import Path
import pyarrow.parquet as pq
from sklearn.ensemble import GradientBoostingClassifier
from reader import sentences, rows, rank, words


def example(record):
    ss = sentences(record["support"])
    if len(ss) < 2:
        return
    key = " ".join(words(record["correct_answer"]))
    if not key:
        return
    hit = [int(" " + key + " " in " " + " ".join(words(s)) + " ") for s in ss]
    if not 0 < sum(hit) < len(ss):
        return
    return record["question"], ss, hit


def convert(t, j=0):
    a = t.children_left[j]
    if a < 0:
        return round(float(t.value[j, 0, 0]) * 0.1, 6)
    return [
        int(t.feature[j]),
        round(float(t.threshold[j]), 7),
        convert(t, a),
        convert(t, t.children_right[j]),
    ]


def main(file):
    x = []
    y = []
    test = []
    seen = set()
    for r in pq.read_table(file).to_pylist():
        e = example(r)
        if not e:
            continue
        q, s, h = e
        key = hashlib.sha256(" ".join(words(r["support"])).encode()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        if int(key[:8], 16) % 5 == 0:
            test.append(e)
        else:
            x.extend(rows(q, s))
            y.extend(h)
    clf = GradientBoostingClassifier(
        n_estimators=60,
        max_depth=3,
        learning_rate=0.1,
        min_samples_leaf=18,
        random_state=137,
    ).fit(x, y)
    Path("reader.json").write_text(
        json.dumps(
            [convert(t[0].tree_) for t in clf.estimators_], separators=(",", ":")
        )
        + "\n"
    )
    print(
        "Training passages",
        len(seen) - len(test),
        "sentences",
        len(x),
        "test passages",
        len(test),
    )
    for name, choose in [
        ("first", lambda q, s: 0),
        ("overlap", lambda q, s: rank(q, s, False)[0]),
        ("learned", lambda q, s: rank(q, s)[0]),
    ]:
        print(
            name, sum(h[choose(q, s)] for q, s, h in test), "of", len(test), flush=True
        )


if __name__ == "__main__":
    main(sys.argv[1])
