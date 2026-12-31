"""Load the pinned benchmark files and split them into dev and held-out.

The split is fixed by a hash, so anyone can rebuild it:
  MATH-500: sha256("math500:" + unique_id)
  GSM8K:    sha256("gsm8k:" + question text)
An item is held-out when the first byte of the hash is odd (about half).
"""
import hashlib
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")


def _is_heldout(key):
    return hashlib.sha256(key.encode("utf-8")).digest()[0] % 2 == 1


def load_math500():
    items = []
    with open(os.path.join(DATA, "math500_test.jsonl"), encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            items.append({
                "id": d["unique_id"],
                "question": d["problem"],
                "answer": d["answer"],
                "subject": d["subject"],
                "level": d["level"],
                "split": "heldout" if _is_heldout("math500:" + d["unique_id"]) else "dev",
            })
    return items


def load_gsm8k():
    import pyarrow.parquet as pq
    table = pq.read_table(os.path.join(DATA, "gsm8k_test.parquet")).to_pylist()
    items = []
    for i, d in enumerate(table):
        final = d["answer"].split("####")[-1].strip().replace(",", "")
        items.append({
            "id": "gsm8k-test-%04d" % i,
            "question": d["question"],
            "answer": final,
            "split": "heldout" if _is_heldout("gsm8k:" + d["question"]) else "dev",
        })
    return items


def load(bench, split=None):
    items = load_math500() if bench == "math500" else load_gsm8k()
    if split:
        items = [x for x in items if x["split"] == split]
    return items


if __name__ == "__main__":
    for b in ("math500", "gsm8k"):
        items = load(b)
        n = sum(x["split"] == "heldout" for x in items)
        print(b, "total", len(items), "dev", len(items) - n, "heldout", n)
