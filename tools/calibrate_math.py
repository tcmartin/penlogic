"""Calibrate the maths operation (ws/worker_stepper.py) on GSM8K dev-check, which neither the step model nor the
reranker was trained on: P(right) by the reranker's top-answer mass, and when the structure part's passage state
gives the same answer.   python3 tools/calibrate_math.py N > core/math_calibration.json"""
import json, os, sys
from fractions import Fraction
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "parts", "math", "gsm2"))
from ws import workers  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 500
import subprocess
rows = json.loads(subprocess.run([os.path.join(ROOT, "parts", "math", ".venv", "bin", "python"), "-c",
                                  "import sys, json; sys.path.insert(0, 'gsm2'); from data import load; "
                                  f"print(json.dumps([[x['question'], x['answer']] for x in load('check')[:{N}]]))"],
                                 cwd=os.path.join(ROOT, "parts", "math"), capture_output=True, text=True).stdout)
BINS = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 1.01]
tab = {"mass": [[0, 0] for _ in BINS[:-1]], "agree": [0, 0], "agree_mass": [[0, 0] for _ in BINS[:-1]]}
for i, (q, gold) in enumerate(rows):
    r = workers.get("stepper")._call("solve", timeout=120, question=q)
    a = r.get("answers") or []
    if not a:
        continue
    p, v = a[0][0], a[0][1]
    ok = Fraction(str(v)) == Fraction(gold)
    b = max(k for k in range(len(BINS) - 1) if p >= BINS[k])
    tab["mass"][b][0 if ok else 1] += 1
    s = workers.get("struct")._call("passage", timeout=120, text=q)
    pa = s.get("answer")
    try:
        agree = pa is not None and Fraction(str(pa)) == Fraction(str(v))
    except (ValueError, ZeroDivisionError):
        agree = False
    if agree:
        tab["agree"][0 if ok else 1] += 1
        tab["agree_mass"][b][0 if ok else 1] += 1
    if i % 50 == 49:
        print(i + 1, json.dumps(tab), file=sys.stderr, flush=True)
print(json.dumps({"bins": BINS, **tab, "n": len(rows), "set": f"GSM8K dev-check[0:{N}]"}, indent=1))
