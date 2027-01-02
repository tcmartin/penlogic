"""Precision of the verifier as a gate on the chosen answer.

For each task the chosen candidate (given weights) is answered only if it passes every hard
check (no extra crashes, not constant, right output type, no confidently predicted property
violated); otherwise the task is abstained. Reports answered / correct / precision, against
answering always.

usage: .venv/bin/python verifier_precision.py POOLS [WEIGHTS.json]
"""
import json
import sys

import rank
import rank_fit
import specs

HARD = [n for n, _ in rank_fit.CHECKS if not n.startswith("not in the largest")]


def hard_ok(f):
    return not any(fn(f) for n, fn in rank_fit.CHECKS if n in HARD)


def main():
    sm = specs.SpecModel.load()
    rows = rank_fit.rows_for(sys.argv[1], sm)
    w = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else {"old_score": 1.0}
    n = ans = ok = ans_g = ok_g = 0
    caught = missed = 0
    for key, fs, ls, cs in rows:
        n += 1
        if not fs:
            continue
        sc = [rank.score(f, w) for f in fs]
        i = max(range(len(sc)), key=lambda k: sc[k])
        ans += 1
        ok += ls[i]
        # gated: best candidate that passes the hard checks
        good = [k for k in range(len(fs)) if hard_ok(fs[k])]
        if good:
            j = max(good, key=lambda k: sc[k])
            ans_g += 1
            ok_g += ls[j]
        if not hard_ok(fs[i]):
            caught += not ls[i]
            missed += ls[i]
    print(f"tasks {n}")
    print(f"answer always:        answered {ans}, correct {ok}, precision {ok / max(1, ans):.3f}")
    print(f"verifier-gated:       answered {ans_g}, correct {ok_g}, precision {ok_g / max(1, ans_g):.3f}")
    print(f"chosen answer flagged by a hard check: wrong {caught}, right {missed}")
    print(f"abstain when flagged: answered {ans - caught - missed}, correct {ok - missed}, "
          f"precision {(ok - missed) / max(1, ans - caught - missed):.3f}")
    print("per check, on the chosen answers (wrong flagged / right flagged):")
    for name, fn in rank_fit.CHECKS:
        a = b = 0
        for key, fs, ls, cs in rows:
            if not fs:
                continue
            sc = [rank.score(f, w) for f in fs]
            i = max(range(len(sc)), key=lambda k: sc[k])
            if fn(fs[i]):
                a += not ls[i]
                b += ls[i]
        print(f"   {name:52} {a:4d} {b:4d}")


if __name__ == "__main__":
    main()
