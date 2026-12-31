"""Score PenLogic on dev/families.json (gen_families.py): pass / wrong / refused, by held-out family and step count.

    python3 -S eval_families.py [--out FILE] [--limit N]
"""
import json, os, sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("PYTHONHASHSEED", "0")
import dev_eval


def main():
    cases = json.load(open(HERE / "dev/families.json"))
    if "--limit" in sys.argv:
        cases = cases[:int(sys.argv[sys.argv.index("--limit") + 1])]
    out, per = [], defaultdict(Counter)
    for c in cases:
        r, text = dev_eval.run_case(c)
        out.append(dict(c, res=r, reply=text[:200]))
        per["held" if c["held"] else "train"][r] += 1
        per[f"steps{c['steps']}"][r] += 1
    for k, v in sorted(per.items()):
        print(f"{k}: {v['pass']}/{sum(v.values())} pass, {v['wrong']} wrong, {v['refuse']} refused")
    if "--out" in sys.argv:
        Path(sys.argv[sys.argv.index("--out") + 1]).write_text("".join(json.dumps(r) + "\n" for r in out))


if __name__ == "__main__":
    main()
