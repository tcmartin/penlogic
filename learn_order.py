"""Learn the transform search order from development runs: transforms used by solved programs first.
Only development-split rows are used (never the holdout)."""
import json, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arc_eval import is_holdout

cnt = Counter()
for run in sys.argv[1:]:
    rows = json.loads(Path(run).read_text())["rows"]
    for r in rows:
        if is_holdout(r["id"]) or not all(b for a, b in r["res"]):
            continue
        m = r["method"].replace("norm:", "")
        if m.startswith("search:") and len(m) > 7:
            for name in m[7:].split(">"):
                cnt[name] += 1
from arcsolve.transforms import build
names = [n for n, f in build()]
order = sorted(names, key=lambda n: (-cnt[n], names.index(n)))
Path("arcsolve/order.json").write_text(json.dumps(order))
print(cnt.most_common())
