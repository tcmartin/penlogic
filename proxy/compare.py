"""Compare two runs task by task and summarise ranking headroom from diagnostics.

    python3 -S proxy/compare.py OLD NEW
"""
import json, os, sys
from collections import Counter
from pathlib import Path

RUNS = Path(os.environ.get("ARC_RUNS", Path(__file__).resolve().parent.parent / "arc-runs"))


def load(n):
    d = json.loads((RUNS / f"{n}.json").read_text())
    return {(r["set"], r["id"]): r for r in d["rows"]}


def sc(r):
    return sum(b for a, b in r["res"]) / len(r["res"])


def fam(m):
    return m.replace("norm:", "").replace("diag:", "").split(":")[0].split(">")[0]


old, new = load(sys.argv[1]), load(sys.argv[2])
for s in ("arc1", "arc2new"):
    ks = [k for k in new if k[0] == s and k in old]
    won = [k for k in ks if sc(new[k]) > sc(old[k])]
    lost = [k for k in ks if sc(new[k]) < sc(old[k])]
    print(f"{s}: {sum(sc(old[k]) for k in ks):.1f} -> {sum(sc(new[k]) for k in ks):.1f}  won {len(won)} lost {len(lost)}")
    print("  won ", [(k[1], new[k]["method"][:40]) for k in won])
    print("  lost", [(k[1], old[k]["method"][:30], new[k]["method"][:30], new[k].get("t_fam")) for k in lost])
    rows = [new[k] for k in ks if new[k].get("diag") is not None]
    if rows:
        rank = Counter()
        for r in rows:
            pos = [i for i, d in enumerate(r["diag"]) if d[2]]
            rank["none" if not pos else min(pos[0], 3)] += 1
        print("  rank of first correct candidate (0-based, 3 = 3 or later):", dict(rank))
        late = [(r["id"], [d[1][:25] for d in r["diag"][:3]]) for r in rows if any(d[2] for d in r["diag"][2:]) and not any(d[2] for d in r["diag"][:2])]
        print("  correct but ranked 3rd or later:", late[:15])
    print("  methods of solved:", Counter(fam(new[k]["method"]) for k in ks if sc(new[k]) > 0).most_common(15))
