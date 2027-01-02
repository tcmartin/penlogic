"""Self-training on generated tasks with whole families held out.

  python3.12 selftrain.py split                 print the family split
  python3.12 selftrain.py compare R0 R1         oracle / top-1 on held-out families, round 0 vs round 1
  .venv/bin/python selftrain.py ranker POOLS    ranker fitted on training families, tested on held-out ones

Held-out families are never harvested, never used to fit the ranker, and are
only searched again in round 1 to measure transfer.
"""
import collections
import json
import sys

HELD_OUT = ("comp-prev_number", "comp-longest_run", "comp-words_filter", "comp-pair_count",
            "comp-digit_loop", "comp-replace_chars", "comp-filter_map_sum", "std-str", "std-statistics")


def family_of(key):
    import synth_tasks
    global _FAM
    try:
        _FAM
    except NameError:
        _FAM = {f"synth/{t.task_id}": t.family for t in synth_tasks.load_all()}
    return _FAM.get(key, "mbpp")


def held(key):
    return family_of(key).startswith(HELD_OUT)


def summary(path, only_held=True):
    out = collections.defaultdict(lambda: [0, 0, 0])
    for line in open(path):
        r = json.loads(line)
        if only_held and not held(r["key"]):
            continue
        f = family_of(r["key"])
        out[f][0] += 1
        out[f][1] += any(c.get("passed") for c in r["cands"])
        if r["cands"]:
            b = max(r["cands"], key=lambda c: c.get("score") or 0)
            out[f][2] += bool(b.get("passed"))
    return out


def compare(p0, p1):
    s0, s1 = summary(p0), summary(p1)
    print(f"{'family':24} {'n':>3} {'oracle r0':>9} {'oracle r1':>9} {'top1 r0':>8} {'top1 r1':>8}")
    tot = [0] * 5
    for f in sorted(set(s0) | set(s1)):
        a, b = s0.get(f, [0, 0, 0]), s1.get(f, [0, 0, 0])
        print(f"{f:24} {a[0]:3d} {a[1]:9d} {b[1]:9d} {a[2]:8d} {b[2]:8d}")
        for i, v in enumerate([a[0], a[1], b[1], a[2], b[2]]):
            tot[i] += v
    print(f"{'total':24} {tot[0]:3d} {tot[1]:9d} {tot[2]:9d} {tot[3]:8d} {tot[4]:8d}")


def ranker(pools, l2=0.1):
    import rank_fit
    import specs
    sm = specs.SpecModel.load()
    rows = rank_fit.rows_for(pools, sm)
    tr = [r for r in rows if not held(r[0])]
    te = [r for r in rows if held(r[0])]
    rank_fit.OFFSET["old_score"] = 1.0
    w, _ = rank_fit.fit(tr, l2=l2)
    print("fit on", len(tr), "tasks of training families; test on", len(te), "tasks of held-out families")
    print("held-out top1 ranker", rank_fit.top1(te, w), "old", rank_fit.top1(te, {"old_score": 1.0}),
          "oracle", sum(any(l) for _, _, l, _ in te))
    by = collections.defaultdict(lambda: [0, 0, 0])
    for key, fs, ls, cs in te:
        f = family_of(key)
        by[f][0] += 1
        if fs:
            import rank
            sc = [rank.score(x, w) for x in fs]
            i = max(range(len(sc)), key=lambda k: sc[k])
            j = max(range(len(fs)), key=lambda k: fs[k].get("old_score", 0))
            by[f][1] += ls[i]
            by[f][2] += ls[j]
    for f, v in sorted(by.items()):
        print(f"   {f:24} n={v[0]:3d} ranker={v[1]:3d} old={v[2]:3d}")
    return w


if __name__ == "__main__":
    if sys.argv[1] == "split":
        import synth_tasks
        c = collections.Counter((t.family.startswith(HELD_OUT), t.family) for t in synth_tasks.load_all())
        for (h, f), n in sorted(c.items()):
            print("HELD " if h else "train", f, n)
    elif sys.argv[1] == "compare":
        compare(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "ranker":
        ranker(sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 0.1)
