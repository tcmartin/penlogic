"""GSM8K train split for development, and the untouched test set.

dev-train / dev-check: sha256("gsm8k-train:" + question), first byte % 5 == 0 -> dev-check
(about 20%). The GSM8K test split is the held-out set; nothing in gsm2 reads it except
the final scoring run (run.py test).
"""
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")


def _part(q):
    return "check" if hashlib.sha256(("gsm8k-train:" + q).encode()).digest()[0] % 5 == 0 else "train"


def load(split):
    import pyarrow.parquet as pq
    name = "gsm8k_test.parquet" if split == "test" else "gsm8k_train.parquet"
    rows = pq.read_table(os.path.join(DATA, name)).to_pylist()
    out = []
    for i, d in enumerate(rows):
        final = d["answer"].split("####")[-1].strip().replace(",", "")
        item = {"id": "%s-%04d" % ("test" if split == "test" else "train", i), "question": d["question"],
                "solution": d["answer"], "answer": final}
        if split == "test":
            out.append(item)
        elif _part(d["question"]) == split:
            out.append(item)
    return out


if __name__ == "__main__":
    for s in ("train", "check"):
        print(s, len(load(s)))
