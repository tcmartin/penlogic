"""Build varied training pools and matching held-out sets (never shown to the teacher or the tables).

Sources on this machine: Python source (pytorch venv site-packages), Rust source (cargo registry),
GSM8K train (step-by-step maths). Held-out sets are split by package/crate/problem so no file or
problem appears on both sides. Every document gets a " = name = " header so the byte LM resets per document."""
import os, glob, random, hashlib
import pyarrow.parquet as pq
OUT = "/srv/ai/projects/nonneural-lm-data/distill"
random.seed(20261231)

def doc(name, body):
    return f" = {name} = \n\n{body.strip()}\n\n"

def held(key, frac):                     # stable split by key
    return int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) / 2**32 < frac

def write_split(name, items, frac, train_cap, held_cap):
    tr, he, ntr, nhe = [], [], 0, 0
    random.shuffle(items)
    for key, title, body in items:
        d = doc(title, body)
        b = len(d.encode())
        if held(key, frac):
            if nhe < held_cap:
                he.append(d); nhe += b
        elif ntr < train_cap:
            tr.append(d); ntr += b
    open(f"{OUT}/pool/{name}.txt", "w").write("".join(tr))
    open(f"{OUT}/heldout/{name}.txt", "w").write("".join(he))
    print(name, "train", ntr, "held-out", nhe, flush=True)

# Python: split by top-level package
SP = "/srv/ai/venvs/pytorch/lib/python3.12/site-packages"
items = []
for p in glob.glob(SP + "/**/*.py", recursive=True):
    s = os.path.getsize(p)
    if s < 400 or s > 200_000:
        continue
    rel = os.path.relpath(p, SP)
    try:
        body = open(p, encoding="utf8").read()
    except Exception:
        continue
    if "\n = " in body:
        continue
    items.append((rel.split("/")[0], rel, body))
write_split("code_py", items, 0.05, 80_000_000, 2_000_000)

# Rust: split by crate directory
RS = os.path.expanduser("~/.cargo/registry/src")
items = []
for p in glob.glob(RS + "/*/*/**/*.rs", recursive=True):
    s = os.path.getsize(p)
    if s < 400 or s > 200_000:
        continue
    rel = os.path.relpath(p, RS).split("/", 1)[1]
    try:
        body = open(p, encoding="utf8").read()
    except Exception:
        continue
    if "\n = " in body:
        continue
    items.append((rel.split("/")[0].rsplit("-", 1)[0], rel, body))
write_split("code_rs", items, 0.05, 40_000_000, 1_500_000)

# GSM8K train: split by problem
t = pq.read_table("/home/trevor/Projects/Research/penlogic-math/data/gsm8k_train.parquet").to_pylist()
items = [(r["question"], f"Problem {i}", "Question: " + r["question"] + "\nAnswer: " + r["answer"]) for i, r in enumerate(t)]
write_split("math_gsm", items, 0.06, 10_000_000, 400_000)
