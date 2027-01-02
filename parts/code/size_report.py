"""Bytes of code and data the solver needs at run time (raw and xz -9)."""
import lzma
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = ["tasks.py", "sandbox.py", "synth.py", "solve.py", "prior.py", "retrieve.py", "checks.py",
        "recur.py", "check_many.py", "probe_run.py"]
DATA = {"corpus (MBPP train/val/prompt solutions)": "data/mbpp_train_corpus.jsonl",
        "library index (stdlib + site-packages functions)": "data/code_index.jsonl"}


def sz(paths):
    raw = b"".join(open(os.path.join(HERE, p), "rb").read() for p in paths)
    return len(raw), len(lzma.compress(raw, preset=9))


r, x = sz(CODE)
print(f"code ({len(CODE)} files): {r:,} bytes raw, {x:,} bytes xz")
for k, p in DATA.items():
    r, x = sz([p])
    print(f"{k}: {r:,} bytes raw, {x:,} bytes xz")
