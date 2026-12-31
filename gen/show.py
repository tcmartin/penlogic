import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gen import concepts as C
name, level, seed = sys.argv[1], int(sys.argv[2]), sys.argv[3]
t = C.make_task(name, level, seed)
if not t:
    print("none"); sys.exit()
for p in t["train"][:2] + t["test"]:
    a, b = p["input"], p["output"]
    for i in range(max(len(a), len(b))):
        ra = "".join(str(v) for v in a[i]).replace("0", ".") if i < len(a) else ""
        rb = "".join(str(v) for v in b[i]).replace("0", ".") if i < len(b) else ""
        print(f"{ra:32s} {rb}")
    print()
