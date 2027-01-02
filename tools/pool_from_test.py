"""Grow the decision table from a scored freeze: join the test run's grades (a hash of each case's final reply and
its grade, written by the suite's run.py) with the system's pattern log (the same hash and the decision pattern,
written by chat.py under PENLOGIC_PATTERN_LOG). Only counts per pattern come out; no case text is read.

    python3 tools/pool_from_test.py RESULTS_DIR TAG [--write]

--write adds the counts to core/calibration.json and records the source in core/calibration_sources.json (each
freeze's test answers join the pool once)."""
import json, os, sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
res, tag = sys.argv[1], sys.argv[2]
grades = json.load(open(os.path.join(res, f"{tag}-test-grades.json")))
pats = {}
for l in open(os.path.join(res, f"{tag}-test-patterns.jsonl")):
    r = json.loads(l)
    pats[r["h"]] = r["pattern"]          # the final reply of a case is the last one logged with that hash
tally = defaultdict(lambda: [0, 0])
for g in grades:
    p = pats.get(g.get("h"))
    if p is None or g["grade"] == "refused" or ":" not in p or p.startswith("core:"):   # core:* = a route name, no decision pattern
        continue
    tally[p][0 if g["grade"] == "right" else 1] += 1
for p, (r, w) in sorted(tally.items()):
    print(f"{p:28} right {r:3}  wrong {w:3}")
if "--write" in sys.argv:
    src_path = os.path.join(ROOT, "core", "calibration_sources.json")
    sources = json.load(open(src_path)) if os.path.exists(src_path) else {}
    key = f"{os.path.basename(os.path.normpath(res))}:{tag}"
    if key in sources:
        sys.exit(f"{key} is already in the pool")
    cal_path = os.path.join(ROOT, "core", "calibration.json")
    cal = json.load(open(cal_path)) if os.path.exists(cal_path) else {}
    for p, (r, w) in tally.items():
        c = cal.get(p, [0, 0])
        cal[p] = [c[0] + r, c[1] + w]
    sources[key] = dict(tally)
    json.dump(dict(sorted(cal.items())), open(cal_path, "w"), indent=1)
    json.dump(sources, open(src_path, "w"), indent=1)
    print("added", key)
