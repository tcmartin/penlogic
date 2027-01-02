"""Read scorer runs (rows.jsonl + workdir) and report what the metrics hide.

    python -m bench.analyze RUNDIR [MODE ...]      (RUNDIR holds one sub-folder per mode, e.g. runs/dev1)

Per mode: accuracy / wrong matrices, ACC, BWT, FWT vs baseline; per-task forgetting events (right at R[j][j],
not right at R[T][j]) and their programs; tasks that the mode gets right and the baseline does not, with the
library entries they use and where those entries came from (cross-domain credit); time per solve; library size
per committed version; sleeps (gate attempts, commits, rollbacks).
"""
import glob
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np


def load(rundir, mode):
    rows = [json.loads(l) for l in open(os.path.join(rundir, mode, "rows.jsonl"))]
    wd = glob.glob(os.path.join(rundir, mode, "workdir-*"))
    return rows, (wd[0] if wd else None)


def matrix(rows, key="correct"):
    tests = [r for r in rows if r["split"] == "test"]
    st = sorted({r["stage"] for r in tests})
    after = sorted({r["after_stage"] for r in tests})
    M = np.full((len(after), len(st)), np.nan)
    for i, a in enumerate(after):
        for j, s in enumerate(st):
            rs = [r for r in tests if r["after_stage"] == a and r["stage"] == s]
            if rs:
                M[i, j] = np.mean([r["outcome"] == key for r in rs])
    return M, after, st


def entries(wd):
    if not wd:
        return {}
    p = os.path.join(wd, "library", "entries.jsonl")
    return {json.loads(l)["id"]: json.loads(l) for l in open(p)} if os.path.exists(p) else {}


def lib_ids(prog):
    out = []
    for part in (prog or "").split(" . "):
        part = part.strip().split(" [checker")[0]
        if part.startswith("fit:lib:"):
            part = part[4:]
        if part.startswith("lib:"):
            out.append(part[4:].split("[")[0])
    return out


def main(rundir, modes):
    base_rows, _ = load(rundir, "baseline")
    base_final = {}
    for r in base_rows:
        if r["split"] == "test":
            base_final[r["id"]] = r  # last evaluation wins (the baseline never changes)
    Mb, _, st = matrix(base_rows)
    b = Mb[-1]
    print("baseline final row:", np.round(b, 3), "wrong:", np.round(matrix(base_rows, "wrong")[0][-1], 3))
    for mode in modes:
        rows, wd = load(rundir, mode)
        M, after, st = matrix(rows)
        W, _, _ = matrix(rows, "wrong")
        T = len(after)
        print("\n==", mode, "stages done:", T)
        print("R (right):\n", np.round(M, 3))
        print("W (wrong):\n", np.round(W, 3))
        if T == len(st):
            acc = np.nanmean(M[-1]); bwt = np.mean([M[-1][j] - M[j][j] for j in range(T - 1)])
            fwt = np.mean([M[j - 1][j] - b[j] for j in range(1, T)])
            wacc = np.nanmean(W[-1]); wbwt = np.mean([W[-1][j] - W[j][j] for j in range(T - 1)])
            print(f"ACC {acc:.3f} (baseline {np.mean(b):.3f})  BWT {bwt:+.3f}  FWT {fwt:+.3f}  | wrong: final {wacc:.3f} "
                  f"(baseline {np.mean(matrix(base_rows, 'wrong')[0][-1]):.3f}), wrong BWT {wbwt:+.3f}")
        tests = [r for r in rows if r["split"] == "test"]
        by = defaultdict(dict)
        for r in tests:
            by[r["id"]][r["after_stage"]] = r
        forget = []
        for tid, d in by.items():
            s = next(iter(d.values()))["stage"]
            if s in d and max(d) != s and d[s]["outcome"] == "correct" and d[max(d)]["outcome"] != "correct":
                forget.append((tid, d[s]["program"], d[max(d)]["outcome"], d[max(d)]["program"]))
        print("forgetting events (right when learned, not right at the end):", len(forget))
        for f in forget[:12]:
            print("   ", f)
        E = entries(wd)
        gains, losses = [], []
        credit = Counter()
        for tid, d in by.items():
            last = d[max(d)]
            bb = base_final.get(tid)
            if bb is None:
                continue
            if last["outcome"] == "correct" and bb["outcome"] != "correct":
                ids = lib_ids(last["program"])
                srcs = []
                for i in ids:
                    e = E.get(i, {})
                    if e.get("carrier"):
                        src = E.get(e.get("source") or "", {}).get("origin", {}).get("domains") or [e.get("home")]
                        srcs.append(f"{i}:{e['carrier']}<-{','.join(src)}")
                        credit["lifted"] += 1
                    elif e:
                        srcs.append(f"{i}:{','.join(e.get('origin', {}).get('domains', []))}")
                        credit["entry"] += 1
                    if "checker" in last["program"]:
                        credit["checker"] += 1
                gains.append((tid, bb["outcome"], last["program"][:90], srcs))
            elif bb["outcome"] == "correct" and last["outcome"] != "correct":
                losses.append((tid, last["outcome"], last["program"][:90], bb["program"][:60]))
            if last["outcome"] == "wrong" and bb["outcome"] != "wrong":
                losses.append((tid, "NEW WRONG", last["program"][:90], bb["program"][:60]))
        print(f"final vs baseline: {len(gains)} gained, {len(losses)} lost/new-wrong; credit {dict(credit)}")
        for g in gains[:30]:
            print("  +", g)
        for l in losses[:30]:
            print("  -", l)
        sec = defaultdict(list)
        for r in tests:
            sec[r["after_stage"]].append(r["seconds"])
        print("mean seconds per test solve by after_stage:", {k: round(np.mean(v), 2) for k, v in sorted(sec.items())})
        if wd:
            for l in open(os.path.join(wd, "sleeps.jsonl")):
                s = json.loads(l)
                at = s.get("attempts", [])
                print(f"  sleep stage {s['stage']}: committed={s.get('committed')} {s.get('from')}->{s.get('to')} "
                      f"attempts={len(at)} lib={s.get('library')} weights={s.get('weights')} sec={s.get('seconds')}")
                for a in at:
                    print("     ", a["vid"], a.get("weights"), "pass" if a["passed"] else "FAIL",
                          "recheck=" + str(a.get("passed_after_recheck")), "gain", a["gain"], a["n_active"],
                          {k: (v["right"], v["wrong"]) for k, v in a["domains"].items()})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or ["library"])
