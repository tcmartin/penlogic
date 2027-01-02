"""Summarise results files for the README."""
import collections
import json
import os

import select_fit
import solve

R = "results"


def dev_from_dump(path):
    recs = select_fit.load([path])
    ok, ab, src = 0, 0, collections.Counter()
    for r in recs:
        best, bs = None, None
        for c in r["all"]:
            s = solve.score(c["features"])
            if bs is None or s > bs:
                best, bs = c, s
        if best is None or bs < solve.WEIGHTS["min_score"]:
            ab += 1
        elif best["passed"]:
            ok += 1
            src[kind(best["source"])] += 1
    return ok, len(recs), ab, src


def kind(s):
    if s.startswith("search"):
        return "search"
    if s == "recurrence":
        return "recurrence"
    k = s.split("-", 1)[1]
    return "template" if k.startswith("template") else k


def heldout(path):
    recs = [json.loads(l) for l in open(path)]
    ok = sum(r["passed"] for r in recs)
    ab = sum(r["abstain"] for r in recs)
    src = collections.Counter(kind(r["source"]) for r in recs if r["passed"])
    refs = collections.Counter(("dev-ref" if "/" in r.get("expr", "") and not r["expr"].startswith("mbpp-train")
                                and r["source"].startswith("retrieval-corpus") else "")
                               for r in recs if r["passed"])
    return ok, len(recs), ab, src, refs


def qwen(path):
    out = {}
    if not os.path.exists(path):
        return out
    for l in open(path):
        r = json.loads(l)
        k = (r["bench"], r["split"])
        a = out.setdefault(k, [0, 0])
        a[0] += r["passed"]
        a[1] += 1
    return out


if __name__ == "__main__":
    for b, f in (("mbpp", "dev-mbpp-v4"), ("humaneval", "dev-he-v4")):
        ok, n, ab, src = dev_from_dump(f"{R}/{f}.jsonl")
        print(f"dev {b}: {ok}/{n} = {ok / n:.3f}, abstained {ab}, solved by {dict(src)}")
    for b in ("mbpp", "humaneval"):
        for suf in ("", "-noretrieval"):
            p = f"{R}/heldout-{b}{suf}.jsonl"
            if os.path.exists(p):
                ok, n, ab, src, refs = heldout(p)
                print(f"heldout {b}{suf}: {ok}/{n} = {ok / n:.3f}, abstained {ab}, solved by {dict(src)}, "
                      f"corpus hits that were dev references: {refs.get('dev-ref', 0)}")
    for k, (ok, n) in sorted(qwen(f"{R}/qwen-graded.jsonl").items()):
        print(f"qwen {k}: {ok}/{n} = {ok / n:.3f}")
