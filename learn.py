"""Expert iteration: learn from verified programs.

  search -> check -> keep verified programs -> retrain priors -> search again

`harvest` reads labelled candidate pools (pool.py) and keeps, for every task
that has one, the verified candidate the current ranker likes best. A
candidate counts as verified when it passes the task's hidden checks: for
MBPP training tasks the asserts, for generated tasks agreement with the
reference program on 40 generated inputs (differential testing). These
programs become documents for the word->operation prior (prior.py, via
$PLC_LEARNED_DOCS) and update the operation base-cost table and the sketch
family table.

usage: python3.12 learn.py harvest POOLS OUT_DOCS [--families-out F] [--exclude-families a,b]
       python3.12 learn.py stats POOLS
"""
import argparse
import collections
import json
import os

import prior

HERE = os.path.dirname(os.path.abspath(__file__))


def _tasks():
    import rank_fit
    return rank_fit.task_index()


def harvest(pool_paths, out_docs, exclude_families=(), only_synth=True, weights=None):
    T = _tasks()
    n_tasks = n_ver = 0
    fam_sources = collections.Counter()
    docs = []
    for pp in pool_paths.split(","):
        for line in open(pp):
            r = json.loads(line)
            t = T.get(r["key"])
            if t is None:
                continue
            fam = getattr(t, "family", "mbpp")
            if any(fam.startswith(x) for x in exclude_families if x):
                continue
            n_tasks += 1
            good = [c for c in r["cands"] if c.get("passed")]
            if not good:
                continue
            n_ver += 1
            # prefer the simplest verified program: search/sketch by cost, then retrieval
            good.sort(key=lambda c: (0 if c["source"].startswith(("search", "sketch")) else 1,
                                     c.get("cost") or 0, -(c.get("score") or 0)))
            best = good[0]
            fam_sources[best["source"].split("-")[0] + ("-" + best["source"].split("-")[1]
                                                          if best["source"].startswith("sketch") else "")] += 1
            if only_synth and t.bench != "synth":
                continue
            docs.append({"key": r["key"], "text": t.description, "name": t.name, "code": best["code"],
                         "source": best["source"], "family": fam})
    with open(out_docs, "w") as fh:
        for d in docs:
            fh.write(json.dumps(d) + "\n")
    print(f"harvest: {n_ver}/{n_tasks} tasks have a verified program; {len(docs)} documents written")
    print("  sources of the kept programs:", dict(fam_sources.most_common()))
    return docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("pools")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--exclude-families", default="")
    ap.add_argument("--all", action="store_true", help="also keep documents for MBPP training tasks")
    a = ap.parse_args()
    if a.cmd == "harvest":
        harvest(a.pools, a.out, a.exclude_families.split(","), only_synth=not a.all)


if __name__ == "__main__":
    main()
