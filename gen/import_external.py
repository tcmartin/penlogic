"""Turn the approved external ARC-like sources into training tasks (data only; no external code is run).

    python3 -S gen/import_external.py rearc N_PER_TASK OUT.jsonl
    python3 -S gen/import_external.py barc N OUT.jsonl [SKIP]

Both sources derive from ARC-AGI-1 *training* tasks. Anything tied to a holdout task ID (RE-ARC task ID, or a
BARC record whose seeds include a holdout ID) is dropped, so the holdout stays clean. Every grid is checked
against the sealed-input hashes again (inputs and outputs).
"""
import hashlib, json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arc_eval import is_holdout
from gen.make import leak_hashes

REARC = Path("/srv/ai/datasets/arc/re-arc-src/re_arc_tasks/re_arc/tasks")
BARC = Path("/media/trevor/New Volume/datasets-nonneural/barc-200k-heavy/data_100k.leakfree.jsonl")


def ok_grid(g):
    return isinstance(g, list) and 0 < len(g) <= 30 and all(isinstance(r, list) and len(r) == len(g[0]) for r in g) \
        and 0 < len(g[0]) <= 30 and all(isinstance(v, int) and 0 <= v <= 9 for r in g for v in r)


def leaked(pairs):
    S = leak_hashes()
    h = lambda g: hashlib.sha256(json.dumps(g, separators=(",", ":")).encode()).hexdigest()
    return any(h(p["input"]) in S or h(p["output"]) in S for p in pairs)


def rearc(n_per, out, j0=0):
    k = drop = 0
    with open(out, "w") as w:
        for f in sorted(REARC.glob("*.json")):
            tid = f.stem
            if is_holdout(tid):
                drop += 1
                continue
            ex = [e for e in json.loads(f.read_text()) if ok_grid(e["input"]) and ok_grid(e["output"])]
            for j in range(j0, j0 + n_per):
                pairs = ex[j * 5:(j + 1) * 5]
                if len(pairs) < 5 or leaked(pairs):
                    continue
                t = {"train": pairs[:4], "test": pairs[4:], "gen": "rearc", "family": "rearc", "level": 0,
                     "seed": f"{tid}-{j}", "id": f"train-rearc-{tid}-{j}", "src": tid}
                w.write(json.dumps(t, separators=(",", ":")) + "\n")
                k += 1
    print(k, "RE-ARC tasks;", drop, "holdout task IDs dropped")


def barc(n, out, skip=0):
    k = hold = bad = 0
    with open(BARC) as fin, open(out, "w") as w:
        for i, line in enumerate(fin):
            if i < skip or i % 7:
                continue
            d = json.loads(line)
            seeds = [s[:-3] for s in d.get("seeds", []) if isinstance(s, str) and s.endswith(".py")]
            if any(is_holdout(s) for s in seeds):
                hold += 1
                continue
            ex = [{"input": a, "output": b} for a, b in d["examples"] if ok_grid(a) and ok_grid(b)]
            if len(ex) < 5 or leaked(ex[:5]) or all(e["input"] == e["output"] for e in ex[:5]):
                bad += 1
                continue
            m = re.search(r"# concepts:\n# (.*)", d["source"])
            concepts = m.group(1).strip() if m else ""
            t = {"train": ex[:4], "test": ex[4:5], "gen": "barc", "family": "barc", "level": 0, "seed": str(i),
                 "id": f"train-barc-{i}", "concepts": concepts}
            w.write(json.dumps(t, separators=(",", ":")) + "\n")
            k += 1
            if k >= n:
                break
    print(k, "BARC tasks;", hold, "records seeded by holdout tasks dropped;", bad, "unusable")


if __name__ == "__main__":
    if sys.argv[1] == "rearc":
        rearc(int(sys.argv[2]), sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 0)
    else:
        barc(int(sys.argv[2]), sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 0)
