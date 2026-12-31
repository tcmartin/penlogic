"""Compare a fixed sparse retriever and a learned choice ranker. Never fit on MMLU."""

import random, json, sys, hashlib
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from knowledge import Ranker


def main(root):
    for p in [
        Path("knowledge.py"),
        Path("blind_qa.py"),
        root / "practice.jsonl",
        root / "mmlu.parquet",
    ]:
        print(p.name, hashlib.sha256(p.read_bytes()).hexdigest(), flush=True)
    dest = root / "choices.json"
    if dest.exists():
        raise FileExistsError(dest)
    model = Ranker(root / "practice.jsonl")
    test = pq.read_table(
        root / "mmlu.parquet", columns=["question", "choices"]
    ).to_pylist()
    assert len(test) == 14042
    rng = random.Random(31415)
    votes = []
    for i in range(0, len(test), 256):
        batch = test[i : i + 256]
        order = [rng.sample(range(4), 4) for row in batch]
        qs = [
            (row["question"], [row["choices"][j] for j in idx])
            for row, idx in zip(batch, order)
        ]
        a, b = model.predict(qs)
        votes.extend([[idx[j], idx[k]] for idx, j, k in zip(order, a, b)])
        if i % 2048 == 0:
            print("predicted", len(votes), flush=True)
    with dest.open("x") as w:
        json.dump(votes, w)
    print("predictions", hashlib.sha256(dest.read_bytes()).hexdigest(), flush=True)
    data = pq.read_table(root / "mmlu.parquet", columns=["answer", "subject"])
    y = np.array(data["answer"])
    subject = np.array(data["subject"])
    hits = np.array(votes) == y[:, None]
    assert len(set(subject)) == 57
    print("ranker, retrieval correct", hits.sum(0), "of", len(y), "micro", hits.mean(0))
    print(
        "macro",
        np.mean([hits[subject == s].mean(0) for s in sorted(set(subject))], axis=0),
    )
    print("ranker-only, retrieval-only", hits[hits[:, 0] != hits[:, 1]].sum(0))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
