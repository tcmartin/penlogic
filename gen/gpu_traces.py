"""Large-volume search traces through the GPU service (gpud adapter, nonneural-gpu gpu-freeze-2): depth-3
search over the 46 GPU-mirrored ops on many training tasks (generated train split, RE-ARC, BARC). Writes a
run file in the self-training format, so gen/learn_cond.py can learn from the verified traces.

    python3 gen/gpu_traces.py NAME TASKS.jsonl [TASKS ...]
"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))), "parts", "gpu"))
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from gpud.adapters import arc as gpu_arc
from gen.make import HELD

name = sys.argv[1]
tasks = []
for f in sys.argv[2:]:
    for l in open(f):
        d = json.loads(l)
        if d.get("gen") in HELD or "heldout" in d["id"] or "blind" in d["id"]:
            continue
        tasks.append(d)
t0 = time.time()
rows = []
for i in range(0, len(tasks), 256):
    batch = tasks[i:i + 256]
    res = gpu_arc.search(batch, depth=3)
    for d, r in zip(batch, res):
        diag = []
        for cost, prog, preds in r[:3]:
            ok = all([list(map(list, p)) == e["output"] for p, e in zip(preds, d["test"])])
            diag.append((cost, "search:" + ">".join(prog), ok))
        good = any(x[2] for x in diag[:2])
        rows.append({"set": d.get("family", "x"), "id": d["id"], "gen": d.get("gen"), "level": d.get("level", 0),
                     "res": [[bool(diag and diag[0][2]), good]], "cpu": 0, "method": diag[0][1] if diag else "none",
                     "diag": diag})
    print(len(rows), "tasks", round(time.time() - t0), "s", sum(1 for r in rows if r["res"][0][1]), "solved", flush=True)
(HERE / "arc-runs" / f"{name}.json").write_text(json.dumps({"budget": "gpu-depth3", "rows": rows}))
