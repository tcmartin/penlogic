"""Record which words filled which parameter names in the dev answer keys."""
import json, re, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from bfcl_eval import items
from tools import split_name, STOP

slots = defaultdict(set)
for cat, q, a in items("dev"):
    for call in a or []:
        (name, params), = call.items()
        for p, opts in params.items():
            for o in opts:
                if isinstance(o, str) and 0 < len(o.split()) <= 3:
                    for w in re.findall(r"[a-z]+", o.lower()):
                        if w not in STOP and len(w) > 2:
                            for t in split_name(p):
                                if t not in STOP:
                                    slots[t].add(w)
Path("slots.json").write_text(json.dumps({k: sorted(v) for k, v in sorted(slots.items())}, indent=0))
print(len(slots), "parameter words,", sum(map(len, slots.values())), "values")
