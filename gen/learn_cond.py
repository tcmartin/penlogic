"""Search-order priors conditioned on task features, learned from verified solve traces.

A trace counts (reward 1) only if its search program reproduces every demonstration AND passes the
leave-one-demo-out colour-map check (verifier as reward). Tasks come from development runs and train-split
generated runs (never holdout, never held-out or blind generators).

    python3 -S gen/learn_cond.py RUN [RUN ...]       (writes arcsolve/order_cond.json)
"""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from arc_eval import is_holdout, RUNS, DATA
from gen.make import HELD
from arcsolve.transforms import build
from arcsolve.search import fits, loo_ok
from arcsolve.g import G
from arcsolve.main import task_bucket

TF = dict(build())


def task_of(row, files):
    if row["id"].startswith("train-"):
        return files.get(row["id"])
    for s in ("arc1", "arc2"):
        p = DATA[s] / (row["id"] + ".json")
        if p.exists():
            return json.loads(p.read_text())
    return None


def main(names):
    files = {}
    for f in sorted((HERE / "gen/data").glob("train-s*.jsonl")):
        for l in open(f):
            d = json.loads(l)
            files[d["id"]] = d
    counts = defaultdict(Counter)
    n = ok = 0
    for name in names:
        for r in json.loads((RUNS / f"{name}.json").read_text())["rows"]:
            if r.get("gen") in HELD or "heldout" in r["id"] or "blind" in r["id"]:
                continue
            if not r["id"].startswith("train-") and is_holdout(r["id"]):
                continue
            ms = [d[1] for d in (r.get("diag") or []) if d[2]]
            if not ms:
                continue
            m = ms[0].replace("norm:", "").replace("diag:", "").split("|")[0]
            if not m.startswith("search:") or len(m) <= 7:
                continue
            path = m[7:].split(">")
            if any(p not in TF for p in path):
                continue
            d = task_of(r, files)
            if d is None:
                continue
            n += 1
            tin = [G(e["input"]) for e in d["train"]]
            tout = [G(e["output"]) for e in d["train"]]
            st = []
            for g in tin:
                for p in path:
                    g = TF[p](g) if g is not None else None
                st.append(g)
            if any(s is None for s in st) or fits(st, tout) is None or not loo_ok(st, tout):
                continue      # not verified: no reward
            ok += 1
            b = task_bucket(tin, tout)
            for p in set(path):
                counts[repr(b)][p] += 1
    (HERE / "arcsolve/order_cond.json").write_text(json.dumps({b: dict(c) for b, c in counts.items()}))
    print(n, "search solutions,", ok, "verified (reward 1);", len(counts), "buckets")


if __name__ == "__main__":
    main(sys.argv[1:])
