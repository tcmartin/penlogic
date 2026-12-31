"""How close is each benchmark task to the retrieval corpus? Word-set Jaccard
between task descriptions and MBPP train/validation/prompt descriptions."""
import json
import sys

import prior
import tasks


def jacc(a, b):
    return len(a & b) / max(1, len(a | b))


def main():
    train = [prior.words(t, n) for _, t, n, _ in prior.corpus(include_dev=False)]
    for b in ("humaneval", "mbpp"):
        for sp in ("dev", "heldout"):
            ts = [t for t in tasks.load(b) if t.split == sp]
            sims = [max(jacc(prior.words(t.description, t.name), w) for w in train) for t in ts]
            hi = sum(1 for s in sims if s >= 0.6)
            print(f"{b} {sp}: tasks {len(ts)}, closest MBPP-train text Jaccard >= 0.6: {hi}, "
                  f"median {sorted(sims)[len(sims) // 2]:.2f}")


main()
