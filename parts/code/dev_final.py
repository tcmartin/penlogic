"""Dev score of the frozen round-2 system from the dev-run dumps.

The dev run (run_eval2.py --dump) stored every candidate with its behaviour
record. This script applies the frozen ranker (data/rank_weights.json) to those
pools, which is exactly the first choice the frozen code makes. Tasks whose
first choice fails the hard checks are listed; the frozen code searches them
again (second pass), so they are re-run end to end with run_eval2.py --second,
and those results replace the pool-based ones.

usage: .venv/bin/python dev_final.py flagged BENCH          print ids whose first choice is flagged
       .venv/bin/python dev_final.py score BENCH SECOND.jsonl combine and report
"""
import json
import sys

import rank
import rank_fit
import solve2
import specs


def first_choices(bench):
    sm = specs.SpecModel.load()
    w = json.load(open(solve2.WEIGHTS_FILE))
    rows = rank_fit.rows_for(f"results/devA-{bench}.pool.jsonl", sm)
    out = {}
    for key, fs, ls, cs in rows:
        if not fs:
            continue
        sc = [rank.score(f, w) for f in fs]
        i = max(range(len(sc)), key=lambda k: sc[k])
        out[key.split("/", 1)[1]] = (bool(ls[i]), solve2.flagged(fs[i]), cs[i]["source"], str(cs[i].get("expr"))[:80])
    return out


def main():
    cmd, bench = sys.argv[1], sys.argv[2]
    fc = first_choices(bench)
    if cmd == "flagged":
        print(",".join(t for t, v in fc.items() if v[1]))
        return
    second = {}
    for line in open(sys.argv[3]):
        r = json.loads(line)
        second[r["task_id"]] = r
    run = [json.loads(l) for l in open(f"results/devA-{bench}.jsonl")]
    n = len(run)
    ok = ab = 0
    first_ok = sum(v[0] for v in fc.values())
    for r in run:
        t = r["task_id"]
        if t in second:
            ok += second[t]["passed"]
            ab += second[t]["abstain"]
        elif t in fc:
            ok += fc[t][0]
        else:
            ab += 1
    print(f"{bench} dev: first choice only {first_ok}/{n}; with second pass {ok}/{n}; abstained {ab}; "
          f"flagged {sum(v[1] for v in fc.values())}")


if __name__ == "__main__":
    main()
