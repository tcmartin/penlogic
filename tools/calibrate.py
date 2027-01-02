"""Fit the core's decision table (core/calibration.json) on scored blind answers only.

    python3 tools/calibrate.py [--splits heldout6,wsblind7,wsblind8,wsblind9] [--write]

The workspace's calibration pool (blind sets scored once, never developed against by the core) is run through
chat.respond with a throwaway learner state. For every answer the core gave, the evidence pattern it was decided
on (core/decide.py) is tallied as right or wrong. Prints counts per pattern, no case text. --write stores
{pattern: [right, wrong]} for decide.p_right.
"""
import json, os, sys, tempfile, time
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("PENLOGIC_STATE", tempfile.mkdtemp(prefix="penlogic-calib-"))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import chat  # noqa: E402
from ws import cases  # noqa: E402
from ws.eval import grade  # noqa: E402
from core.read import read  # noqa: E402
from core.facts import self_contained  # noqa: E402

splits = "heldout6,wsblind7,wsblind8,wsblind9"
if "--splits" in sys.argv:
    splits = sys.argv[sys.argv.index("--splits") + 1]
tally = defaultdict(lambda: [0, 0])
seen = 0
t0 = time.time()
for split in splits.split(","):
    for c in cases.split(split):
        if c.image or c.audio:
            continue
        msgs = [{"role": "user", "content": t} for t in c.pre] + [{"role": "user", "content": c.text}]
        t = read(c.text)
        if not (t and t.safe) and not self_contained(msgs):
            continue
        seen += 1
        text, _ = chat.respond(msgs)
        ev = chat._ROUTE.get("evidence") or {}
        pat = ev.get("pattern")
        if not pat or not str(chat._ROUTE.get("route", "")).startswith("core:"):
            continue
        g = grade(c, text)
        if g != "refuse":
            tally[pat][0 if g == "pass" else 1] += 1
print(f"{seen} pool cases the core could act on, {time.time() - t0:.0f} s")
for p, (r, w) in sorted(tally.items()):
    print(f"{p:24} right {r:3}  wrong {w:3}")
if "--write" in sys.argv:
    path = os.path.join(ROOT, "core", "calibration.json")
    json.dump(dict(sorted(tally.items())), open(path, "w"), indent=1)
    print("wrote", path)
