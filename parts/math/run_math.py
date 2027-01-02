"""Run the rule-based MATH solver on a split and score it.

python run_math.py dev|heldout [--workers N]
Writes results/math500_<split>.jsonl and prints a table by subject.
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def work(item):
    from mathsolve import solve
    from grade import math_equal
    try:
        ans, how = solve(item["question"])
    except Exception as e:  # never crash the run
        ans, how = None, None
    ok = bool(ans is not None and math_equal(ans, item["answer"]))
    return {"id": item["id"], "subject": item["subject"], "level": item["level"],
            "pred": ans, "handler": how, "gold": item["answer"], "correct": ok}


def table(rows, title):
    by = defaultdict(list)
    for r in rows:
        by[r["subject"]].append(r)
    lines = [title, "%-24s %5s %9s %8s %9s" % ("subject", "n", "answered", "correct", "precision")]
    for subj in sorted(by) + ["ALL"]:
        rs = rows if subj == "ALL" else by[subj]
        a = sum(r["pred"] is not None for r in rs)
        c = sum(r["correct"] for r in rs)
        lines.append("%-24s %5d %9d %8d %9s" % (subj, len(rs), a, c, ("%.0f%%" % (100 * c / a)) if a else "-"))
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("split")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    from data_split import load
    items = load("math500", args.split)
    with Pool(args.workers, maxtasksperchild=20) as pool:
        rows = pool.map(work, items, chunksize=1)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "math500_%s.jsonl" % args.split), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(table(rows, "MATH-500 %s" % args.split))
    hand = defaultdict(lambda: [0, 0])
    for r in rows:
        if r["handler"]:
            hand[r["handler"]][0] += 1
            hand[r["handler"]][1] += r["correct"]
    for h, (a, c) in sorted(hand.items(), key=lambda kv: -kv[1][0]):
        print("  %-28s answered %3d correct %3d" % (h, a, c))
