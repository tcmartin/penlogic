"""Task difficulty features (computed from demonstrations and test inputs only, never test outputs)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arc_eval import DATA, is_holdout


def comps(g, bg):
    h, w = len(g), len(g[0])
    seen = [[False] * w for _ in range(h)]
    n = 0
    for y in range(h):
        for x in range(w):
            if seen[y][x] or g[y][x] == bg:
                continue
            n += 1
            st = [(y, x)]
            seen[y][x] = True
            c = g[y][x]
            while st:
                a, b = st.pop()
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        p, q = a + dy, b + dx
                        if 0 <= p < h and 0 <= q < w and not seen[p][q] and g[p][q] == c:
                            seen[p][q] = True
                            st.append((p, q))
    return n


def bg(g):
    from collections import Counter
    return Counter(v for r in g for v in r).most_common(1)[0][0]


def feats(d):
    tr = d["train"]
    ins = [e["input"] for e in tr] + [e["input"] for e in d["test"]]
    outs = [e["output"] for e in tr]
    area = lambda g: len(g) * len(g[0])
    same = all(len(e["input"]) == len(e["output"]) and len(e["input"][0]) == len(e["output"][0]) for e in tr)
    smaller = all(area(e["output"]) < area(e["input"]) for e in tr)
    changed = []
    for e in tr:
        if same:
            a, b = e["input"], e["output"]
            changed.append(sum(x != y for r, s in zip(a, b) for x, y in zip(r, s)) / area(a))
    ncol = max(len({v for r in g for v in r}) for g in ins + outs)
    objs = max(comps(g, bg(g)) for g in ins)
    oobjs = max(comps(g, bg(g)) for g in outs)
    return {"demos": len(tr), "tests": len(d["test"]), "in_area": max(area(g) for g in ins),
            "out_area": max(area(g) for g in outs), "test_area": max(area(e["input"]) for e in d["test"]),
            "same": same, "smaller": smaller, "changed": round(sum(changed) / len(changed), 3) if changed else None,
            "ncol": ncol, "objs": objs, "out_objs": oobjs}


def all_feats():
    a1 = {p.stem for p in DATA["arc1"].glob("*.json")}
    rows = []
    for s in ("arc1", "arc2new"):
        for p in sorted(DATA[s.replace("new", "")].glob("*.json")):
            if s == "arc2new" and p.stem in a1:
                continue
            f = feats(json.loads(p.read_text()))
            f.update(set=s, id=p.stem, holdout=is_holdout(p.stem))
            rows.append(f)
    return rows


if __name__ == "__main__":
    rows = all_feats()
    Path(sys.argv[1]).write_text(json.dumps(rows))
    print(len(rows))
