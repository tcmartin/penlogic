"""Golden gate on development games: no game may clear fewer levels than the recorded golden run.

    python gate.py RESULTS_DIR [RESULTS_DIR ...]          check (levels summed over the given seeds)
    python gate.py --record RESULTS_DIR [...]             overwrite golden.json from these runs
"""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
GOLD = HERE / "golden.json"


def levels(dirs):
    tot = {}
    for d in dirs:
        for p in Path(d).glob("*.json"):
            r = json.loads(p.read_text())
            g = r["game"].split("-")[0]
            tot[g] = tot.get(g, 0) + r["levels"]
    return tot


def main():
    args = sys.argv[1:]
    if args and args[0] == "--record":
        lv = levels(args[1:])
        GOLD.write_text(json.dumps(dict(seeds=len(args) - 1, levels=lv), indent=1, sort_keys=True))
        print("recorded", lv, "total", sum(lv.values()))
        return
    gold = json.loads(GOLD.read_text())
    lv = levels(args)
    assert len(args) == gold["seeds"], "use the same number of seeds as the golden run"
    bad = {g: (lv.get(g, 0), n) for g, n in gold["levels"].items() if lv.get(g, 0) < n}
    print("total", sum(lv.values()), "golden", sum(gold["levels"].values()))
    if bad:
        print("REGRESSION", bad)
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
