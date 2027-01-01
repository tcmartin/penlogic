"""TD learning of a value for partial parses, with the automatic checks as the reward (learning time only).

    python3 -S learn_td.py [N]        writes op biases into learned_spot.json (key "op"), log on stdout

The chart in spot.parse_tokens builds typed values bottom-up; every value above a leaf comes from one
operation application. For each unlabeled request this script records the applications, rebuilds the
derivation of the reported reading (an application is on it if its result is a reported value or an argument
of an application on it), and scores the reading with checks.py (1 = answered, every value used, answer kind
fits the question; 0 = answered but a check fails). Refusals give no derivation and are skipped.

TD(lambda) along each derivation, leaves first: the value of an operation moves toward a mix of the value of
the application that consumed its result and the final reward; the root moves toward the reward. An
operation's learned value becomes a cost bias in the chart (low-value operations cost more), so the search
tries high-value partial parses first and near-tied readings are ordered by what has passed the checks before.
Labels are used only to measure the effect on held-out families and dev-train.
"""
import json, os, random, sys
from collections import defaultdict, Counter
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("PYTHONHASHSEED", "0")
import spot, flow, checks, dev_eval, learn_eval, mixed_train

LOG = []
_apply = spot.apply
FINE = bool(os.environ.get("FINE"))  # the finer check: coverage of every word, plus answer kind
if FINE:
    spot.IGNORE = None


def apply(f, e, args):
    v = _apply(f, e, args)
    if v is not None and len(e) > 2:
        LOG.append((e[2], [repr(spot.unv(a)) for a in args], repr(spot.unv(v))))
    return v


def derivation():
    """Applications on the reported reading, leaves first."""
    need = {repr(v) for v in flow.LAST_VALUES}
    path = []
    for op, args, res in reversed(LOG):
        if res in need:
            path.append(op)
            need.update(args)
            need.discard(res)
    return path[::-1]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 900
    alpha, lam = 0.1, 0.7
    spot.apply = apply
    rng = random.Random(5)
    fam = json.load(open(HERE / "dev/families.json"))
    pool = [{"turns": c["turns"]} for c in fam if not c["held"]]
    pool += [{"turns": c["turns"]} for c in json.load(open(HERE / "dev/dev_cases.json")) if c["split"] == "train"]
    pool += [{"turns": c[1]} for c in mixed_train.CASES if learn_eval.split_of(c) == "train"]
    V = defaultdict(lambda: 0.9)
    seen = Counter()
    stats = Counter()
    for c in rng.sample(pool, min(n, len(pool))):
        LOG.clear()
        st, _ = checks.check({"turns": c["turns"], "expect": []}, coverage=FINE)
        stats[st] += 1
        if st == "refused":
            continue
        r = 1.0 if st == "ok" else 0.0
        path = derivation()
        for k, op in enumerate(path):  # leaves first; the next application on the path consumed this one
            nxt = V[path[k + 1]] if k + 1 < len(path) else r
            V[op] += alpha * ((1 - lam) * nxt + lam * r - V[op])
            seen[op] += 1
    mean = sum(V[o] for o in seen) / max(1, len(seen))
    bias = {str(o): round(min(1.0, max(-0.3, 2 * (mean - V[o]))), 2) for o in seen if seen[o] >= 5 and abs(mean - V[o]) > 0.02}
    print(dict(stats), f"{len(seen)} operations seen, mean value {mean:.3f}")
    for o in sorted(seen, key=lambda o: V[o]):
        print(f"  op {o:3d} {spot.OPS[o][0].pattern[15:60]!r}: value {V[o]:.3f} over {seen[o]} derivations, bias {bias.get(str(o), 0)}")
    out = HERE / "learned_spot.json"
    cur = json.loads(out.read_text()) if out.exists() else {}
    cur["op"] = bias
    Path(os.environ.get("TD_OUT", out)).write_text(json.dumps(cur, separators=(",", ":")))


if __name__ == "__main__":
    main()
