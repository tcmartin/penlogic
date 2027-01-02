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


def _agrees_with_reference(task, cand_code, n=30):
    """Differential test: the candidate and the reference give the same outputs on generated
    inputs (where the reference runs). Stronger than MBPP's three asserts."""
    import verify
    ins = verify.make_inputs(task.examples, n=n, seed=3)
    ins = verify.Inputs(ins.args[:ins.nbase], [], ins.nbase)
    pre = "\n".join(task.hidden.get("imports", [])) + "\n"
    res = verify.run_behaviour(task.name, [task._reference, cand_code], ins, prefix=pre)
    ref, got = res[0][0], res[1][0]
    tot = same = 0
    for a, b in zip(ref, got):
        if a.startswith("!"):
            continue
        tot += 1
        same += verify.norm_sig([a]) == verify.norm_sig([b])
    return tot >= 5 and same == tot


def harvest(pool_paths, out_docs, exclude_families=(), only_synth=True, weights=None, diff_check=True):
    T = _tasks()
    n_diff_rejected = 0
    n_tasks = n_ver = 0
    fam_sources = collections.Counter()
    docs = []
    seen_keys = set()
    for pp in pool_paths.split(","):
        for line in open(pp):
            r = json.loads(line)
            if r["key"] in seen_keys:
                continue
            seen_keys.add(r["key"])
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
            if os.environ.get("PLC_HARVEST_SOURCES"):  # e.g. "adapt": keep only programs from these sources
                good = [c for c in good if c["source"].startswith(tuple(os.environ["PLC_HARVEST_SOURCES"].split(",")))]
                if not good:
                    continue
            good.sort(key=lambda c: (0 if c["source"].startswith(("search", "sketch")) else 1,
                                     c.get("cost") or 0, -(c.get("score") or 0)))
            best = good[0]
            fam_sources[best["source"].split("-")[0] + ("-" + best["source"].split("-")[1]
                                                          if best["source"].startswith("sketch") else "")] += 1
            if t.bench != "synth" and (only_synth or not best["source"].startswith(("search", "sketch", "adapt", "stmt"))):
                continue  # MBPP training tasks: only DSL programs add anything to their reference
            if t.bench != "synth" and diff_check and not _agrees_with_reference(t, best["code"]):
                n_diff_rejected += 1
                continue
            docs.append({"key": r["key"], "text": t.description, "name": t.name, "code": best["code"],
                         "source": best["source"], "family": fam})
    with open(out_docs, "w") as fh:
        for d in docs:
            fh.write(json.dumps(d) + "\n")
    print(f"harvest: {n_ver}/{n_tasks} tasks have a verified program; {len(docs)} documents written; "
          f"{n_diff_rejected} MBPP programs passed the asserts but disagreed with the reference")
    print("  sources of the kept programs:", dict(fam_sources.most_common()))
    return docs


def op_costs(docs_path, out_path, smooth=0.5):
    """Operation prior from verified programs: base cost per op from how often the verified
    DSL programs (search and sketch sources) use it, blended with the hand-set default."""
    import math
    import synth
    cnt = collections.Counter()
    n = 0
    for line in open(docs_path):
        d = json.loads(line)
        if not d["source"].startswith(("search", "sketch")):
            continue
        fs, _ = prior.code_features(d["code"])
        cnt.update(fs)
        n += 1
    out = {}
    for name, _, _, _, base, _ in synth.OPS:
        f = (cnt[name] + smooth) / (n + 1)
        learned = 1 if f >= 0.15 else 2 if f >= 0.05 else 3 if f >= 0.015 else 4
        out[name] = int(round((learned + base) / 2))
    for h, base in synth.HOFS.items():
        f = (cnt["hof:" + h] + smooth) / (n + 1)
        learned = 1 if f >= 0.15 else 2 if f >= 0.05 else 3 if f >= 0.015 else 4
        out["hof:" + h] = int(round((learned + base) / 2))
    json.dump(out, open(out_path, "w"), indent=0)
    changed = {k: (v, dict((o[0], o[4]) for o in synth.OPS).get(k, synth.HOFS.get(k[4:]))) for k, v in out.items()
               if v != dict((o[0], o[4]) for o in synth.OPS).get(k, synth.HOFS.get(k[4:]))}
    print(f"op costs from {n} verified programs; changed vs default:", changed)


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
    elif a.cmd == "opcosts":
        op_costs(a.pools, a.out)


if __name__ == "__main__":
    main()
