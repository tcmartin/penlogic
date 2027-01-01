"""Learn which unexplained words must stop an answer (writes learned_block.json).

    python3 -S learn_block.py

The typed search drops words it cannot explain. Most are chatter ("quick", "homework"), but some name an
operation the grammar does not have ("palindrome", "consonants", "weekend"); dropping those gives a wrong
answer. From outcomes on train, dev-train and the blind probe set: a word is a candidate if it was left
unexplained in a wrong answer and never in a passing one. A candidate is kept if it was unexplained in at least
two wrong answers, and blocking it removes wrong answers and costs no passes on every case where it appears.
"""
import json, os, re, sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("PYTHONHASHSEED", "0")
import spot, dev_eval, learn_eval, mixed_train

OUT = HERE / "learned_block.json"
BLIND = Path(os.environ.get("BLIND", "/tmp/claude-1001/s/092890535642/scratchpad/blind_probes.json"))
SEEN = []
_tokens = spot.tokens


def tokens(f, s, text):
    t = _tokens(f, s, text)
    SEEN.extend(x[3].lower() for x in t if x[2] == "w" and len(x[3]) > 3)
    return t


def run(c):
    SEEN.clear()
    r = dev_eval.run_case(c)[0]
    return r, set(SEEN)


def main():
    spot.tokens = tokens
    cases = [c for c in json.load(open(HERE / "dev/dev_cases.json")) if c["split"] == "train"]
    cases += [{"turns": c[1], "expect": c[2]} for c in mixed_train.CASES if learn_eval.split_of(c) == "train"]
    if BLIND.exists():
        cases += [{"turns": t, "expect": e} for _, t, e in json.load(open(BLIND))]
    res = [run(c) for c in cases]
    by = defaultdict(Counter)
    for r, ws in res:
        for w in ws:
            by[w][r] += 1
    cands = sorted((w for w, c in by.items() if c["wrong"] and not c["pass"]), key=lambda w: -by[w]["wrong"])
    print(len(cases), "cases,", dict(Counter(r for r, _ in res)), len(cands), "candidates", flush=True)
    keep = json.loads(OUT.read_text()) if OUT.exists() else []
    for w in cands:
        touched = [c for c, (r, ws) in zip(cases, res) if w in ws]
        before = Counter(r for c, (r, ws) in zip(cases, res) if w in ws)
        spot.BLOCK.add(w)
        after = Counter(dev_eval.run_case(c)[0] for c in touched)
        ok = before["wrong"] >= 2 and after["wrong"] < before["wrong"] and after["pass"] >= before["pass"]  # one case is not evidence
        print(f"  {w}: {dict(before)} -> {dict(after)}: {'kept' if ok else 'rejected'}", flush=True)
        if ok:
            keep.append(w)
        else:
            spot.BLOCK.discard(w)
    OUT.write_text(json.dumps(sorted(set(keep)), separators=(",", ":")))
    print("blocked", sorted(set(keep)))


if __name__ == "__main__":
    main()
