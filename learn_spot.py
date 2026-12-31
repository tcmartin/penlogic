"""Learn the plan-cost weights of spot.py from dev-train outcomes (coordinate search).

    python3 -S learn_spot.py            writes learned_spot.json

Each weight in spot.COST is tried at a lower and a higher value, one at a time. A change is kept when
the dev-train score (passes minus twice the wrong answers) rises and neither the train split nor the
golden suite loses a pass. dev-check and the held-out style are never used here.
"""
import json, os, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("PYTHONHASHSEED", "0")
import spot, dev_eval, learn_eval, mixed_train, golden

DEV = [c for c in json.load(open(HERE / "dev/dev_cases.json")) if c["split"] == "train"]
TRAIN = [c for c in mixed_train.CASES if learn_eval.split_of(c) == "train"]
KEYS = ["margin", "imp", "ctx", "piece", "weak", "skipref", "scope", "qtype", "max", "ref", "side"]


def dev_score():
    c = Counter(dev_eval.run_case(x)[0] for x in DEV)
    return c["pass"] - 2 * c["wrong"], c


def guards():
    t = Counter(learn_eval.run_case(x)[0] for x in TRAIN)["pass"]
    g = Counter(golden.score_mixed().values())["pass"]
    return t, g


def main():
    default = dict(spot.COST)
    best, cnt = dev_score()
    t0, g0 = guards()
    print("start", best, dict(cnt), "train", t0, "golden-mixed", g0, flush=True)
    for k in KEYS:
        base = spot.COST[k]
        for v in (round(base * 0.6, 2), round(base * 1.5, 2)):
            spot.COST[k] = v
            sc, c = dev_score()
            ok = sc > best
            if ok:
                t, g = guards()
                ok = t >= t0 and g >= g0
            print(f"{k}={v}: dev {sc} {dict(c)} {'kept' if ok else 'rejected'}", flush=True)
            if ok:
                best, base = sc, v
            spot.COST[k] = base
    learned = {k: spot.COST[k] for k in KEYS if spot.COST[k] != default[k]}     # only what moved
    (HERE / "learned_spot.json").write_text(json.dumps(learned, separators=(",", ":")))
    print("learned", learned)


if __name__ == "__main__":
    main()
