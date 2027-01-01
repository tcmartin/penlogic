"""Write tasks from the blind generators (gen/blind/), with the sealed-input leak filter.

    python3 -S gen/make_blind.py N OUT.jsonl [START]
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import importlib
mod = sys.argv[sys.argv.index("--module") + 1] if "--module" in sys.argv else "gen.blind.blind_concepts"
importlib.import_module(mod)   # registers the generators
from gen.blind_api import BLIND_GENS, make_blind_task
from gen.make import leaked

n, out = int(sys.argv[1]), sys.argv[2]
start = int(sys.argv[3]) if len(sys.argv) > 3 and not sys.argv[3].startswith("--") else 0
names = sorted(BLIND_GENS)
k = 0
i = start
drops = 0
with open(out, "w") as w:
    while k < n and i < start + 50 * n:
        name = names[i % len(names)]
        level = (i // len(names)) % 4
        t = make_blind_task(name, level, f"blind{i}", noise=0.03 if i % 3 == 0 else 0.0)
        i += 1
        if t is None:
            continue
        if leaked(t):
            drops += 1
            continue
        t["id"] = f"blind-{name}-{level}-blind{i - 1}"
        w.write(json.dumps(t, separators=(",", ":")) + "\n")
        k += 1
print(k, "tasks written,", drops, "dropped by the leak filter")
