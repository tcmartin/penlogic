"""False-alarm rate of mined specifications: how often does the true test output break a property that
held on every demonstration? (development split and train-split generated tasks only)"""
import json, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import arc_eval
from arcsolve import spec
from arcsolve.g import G
from gen.make import HELD

mined, alarms = Counter(), Counter()
tasks = [json.loads(Path(p).read_text()) for s, p in arc_eval.tasks(["arc1", "arc2new"], "dev")]
for f in sys.argv[1:]:
    tasks += [json.loads(l) for l in open(f) if json.loads(l).get("gen") not in HELD]
nt = 0
for d in tasks:
    tin = [G(e["input"]) for e in d["train"]]
    tout = [G(e["output"]) for e in d["train"]]
    sp = spec.mine(tin, tout)
    nt += 1
    for name in sp:
        mined[name] += 1
        if not all(spec.PROPS[name](G(e["input"]), G(e["output"])) for e in d["test"]):
            alarms[name] += 1
print(nt, "tasks")
for name in sorted(mined, key=lambda n: -alarms[n] / mined[n]):
    print(f"  {name:20s} held on demos {mined[name]:5d}  broken by the true test output {alarms[name]:4d} ({100*alarms[name]/mined[name]:.1f}%)")
