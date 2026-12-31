"""CPU throughput of the same brute-force search (no dedup, every program on every grid), for comparison."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import json
from arcsolve.transforms import build
from arcsolve.g import G
import re
_src = (Path(__file__).resolve().parent / 'tdsl.py').read_text()
names = re.findall(r'\("(\w+)"', _src[_src.index('OPS = ['):_src.index('def to_batch')])
TF = [(n, f) for n, f in build() if n in names]
tasks = [json.loads(l) for l in open(sys.argv[1]).read().splitlines()[:int(sys.argv[2])]]
t0 = time.process_time()
ev = 0
for t in tasks:
    grids = [G(p["input"]) for p in t["train"] + t["test"]]
    level = [grids]
    for d in range(2):
        nxt = []
        for st in level:
            for n, f in TF:
                out = []
                for g in st:
                    try:
                        z = f(g) if g is not None else None
                    except Exception:
                        z = None
                    out.append(z)
                    ev += 1
                nxt.append(out)
        level = nxt
dt = time.process_time() - t0
print(f"cpu python depth 2 brute force: {len(tasks)} tasks, {ev} grid-evals in {dt:.1f} CPU-s = {ev/dt/1e6:.3f} M grid-evals per CPU-second ({len(tasks)/dt:.2f} tasks per CPU-s)")
