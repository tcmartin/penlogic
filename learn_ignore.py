"""Learn which unexplained words may be ignored (writes learned_ignore.json).

    python3 -S learn_ignore.py

Coverage check (spot.parse): a reading may leave a content word unexplained only if the word is on the
ignorable list; otherwise the clause is refused. The list is learned from outcomes on train, dev-train, blind
probe sets 1 and 3 and the training part of the paraphrase families: a word is ignorable if it was left
unexplained in at least K passing answers and in wrong answers at most R times as often. Words never seen are not ignorable, so
unfamiliar wording is refused rather than answered from the words we happen to know.
"""
import json, os, sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("PYTHONHASHSEED", "0")
import spot, dev_eval, learn_eval, mixed_train

K, R = int(os.environ.get("K", 2)), float(os.environ.get("R", 0.1))
S = Path("/tmp/claude-1001/s/092890535642/scratchpad")
SEEN = []
_dropped = spot.dropped


def dropped(toks, wop):
    d = _dropped(toks, wop)
    SEEN.extend(t[3].lower() for t in d)
    return d


def main():
    spot.dropped = dropped
    spot.IGNORE = None  # record without the check
    cases = [c for c in json.load(open(HERE / "dev/dev_cases.json")) if c["split"] == "train"]
    cases += [{"turns": c[1], "expect": c[2]} for c in mixed_train.CASES if learn_eval.split_of(c) == "train"]
    for f in ("blind_probes.json", "blind_probes3.json"):
        if (S / f).exists():
            cases += [{"turns": t, "expect": e} for _, t, e in json.load(open(S / f))]
    cases += [c for c in json.load(open(HERE / "dev/families.json")) if not c["held"]][:1500]
    by = defaultdict(Counter)
    tot = Counter()
    for c in cases:
        SEEN.clear()
        r = dev_eval.run_case(c)[0]
        tot[r] += 1
        for w in set(SEEN):
            by[w][r] += 1
    (S / "pl/ignore_counts.json").write_text(json.dumps({w: dict(c) for w, c in by.items()}))
    ign = sorted(w for w, c in by.items() if c["pass"] >= K and c["wrong"] <= R * c["pass"] and w not in spot.BLOCK)
    (HERE / "learned_ignore.json").write_text(json.dumps(ign, separators=(",", ":")))
    print(len(cases), "cases", dict(tot), len(by), "words seen unexplained,", len(ign), "ignorable")
    print("not ignorable, most frequent:", sorted((w for w in by if w not in ign), key=lambda w: -sum(by[w].values()))[:60])


if __name__ == "__main__":
    main()
