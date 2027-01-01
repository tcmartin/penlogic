"""Learn phrase -> canonical-phrase mappings for spot.py from data (writes learned_cues.json).

    python3 -S learn_cues.py [rounds]

A mapping replaces an unfamiliar phrase with the system's own wording ("reduced by" -> "minus").
Search is counterfactual: for word n-grams that recur in requests the parser refuses or gets wrong,
try each canonical phrase in their place and keep the swaps that make the parse work.

Two checks, the first without labels:
1. Agreement: on synthetic cases the rewritten request must give the same final answer as its twin
   (the same instance in plain wording, gen_families.py). On real cases, where there is no twin, the
   parse must pass.
2. Replay: over every evidence case containing the phrase, the mapping must add at least two passes
   and no wrong answers.
Curriculum: round r adds synthetic cases with r steps; the last round adds dev-train and train.
Held-out families, dev-check and the held-out style are never read here.
"""
import json, os, re, sys, time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("PYTHONHASHSEED", "0")
import spot, dev_eval, learn_eval, mixed_train

CANON = ["backwards", "in capitals", "the number of letters in", "the number of vowels in", "in words", "squared",
         "doubled", "half of", "plus", "minus", "times", "divided by", "the digit sum of", "the largest number in",
         "the smallest number in", "the sum of", "the first number in", "the last number in", "the weekday of",
         "how many numbers are in", "the number of", "the total of", "add", "subtract", "multiply", "and", "of", ""]
LEARNED = HERE / "learned_cues.json"
STOP = set("the a an of in to is it that this what me please and then i you be for on with by as at".split())


def evidence(r, last):
    fam = [c for c in json.load(open(HERE / "dev/families.json")) if not c["held"] and c["steps"] <= r]
    if not last:
        return fam
    dev = [c for c in json.load(open(HERE / "dev/dev_cases.json")) if c["split"] == "train"]
    tr = [{"turns": c[1], "expect": c[2]} for c in mixed_train.CASES if learn_eval.split_of(c) == "train"]
    return fam + dev + tr


def final(text):
    return re.split(r";\s*", text.strip().rstrip("."))[-1].lower()


def text_of(c):
    return " ".join(t for t in c["turns"] if not t.startswith("@")).lower()


def ngrams(c):
    ws = re.findall(r"[a-z']+|\d+|\S", re.sub(r"'[^']*'|\[[^\]]*\]", " # ", text_of(c)))
    out = set()
    for n in (1, 2, 3, 4):
        for i in range(len(ws) - n + 1):
            g = ws[i:i + n]
            if all(re.fullmatch(r"[a-z]+", w) for w in g) and not all(w in STOP for w in g) and g[0] not in ("and", "then") and not spot.ANY.fullmatch(" ".join(g)):
                out.add(" ".join(g))
    return out


def swap(c, p, q):
    rx = re.compile(r"\b" + re.escape(p) + r"\b", re.I)
    d = dict(c, turns=[t if t.startswith("@") else re.sub(r"\s+", " ", rx.sub(q, t)) for t in c["turns"]])
    d.pop("_twin", None)
    return d


TWIN = {}


def agrees(c):
    """Label-free on synthetic cases: the rewritten request answers and agrees with its plain twin.
    Real cases have no twin, so there the label decides."""
    res, text = dev_eval.run_case(c)
    if "twin" not in c:
        return res == "pass"
    if res == "refuse":
        return False
    key = c["twin"][0]
    if key not in TWIN:
        TWIN[key] = dev_eval.run_case({"turns": c["twin"], "expect": c["expect"]})
    tw = TWIN[key]
    return tw[0] != "refuse" and final(tw[1]) == final(text)


def score(cases):
    return Counter(dev_eval.run_case(c)[0] for c in cases)


def install(p, q):
    spot.REWRITE.insert(0, (r"\b" + re.escape(p) + r"\b", q))


def main():
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    learned = json.loads(LEARNED.read_text()) if LEARNED.exists() else []
    for p, q in learned:
        install(p, q)
    for r in range(1, rounds + 1):
        t0 = time.time()
        cases = evidence(min(r, 3), r == rounds)
        res = [dev_eval.run_case(c)[0] for c in cases]
        failing = [c for c, x in zip(cases, res) if x != "pass"]
        grams = Counter(g for c in failing for g in ngrams(c))
        print(f"round {r}: {len(cases)} cases, {dict(Counter(res))}, {len(grams)} n-grams ({time.time() - t0:.0f}s)", flush=True)
        tried = 0
        for g, k in grams.most_common():
            if k < 3 or tried >= 160:
                break
            if any(g == p or g in p or p in g for p, _ in learned):
                continue
            tried += 1
            sample = [c for c in failing if g in ngrams(c)][:6]
            best = None
            for q in CANON:
                if q == g:
                    continue
                ok = sum(agrees(swap(c, g, q)) for c in sample)
                if ok >= max(2, (len(sample) + 1) // 2) and (best is None or ok > best[0]):
                    best = (ok, q)
            if not best:
                continue
            q = best[1]
            touched = [c for c in cases if re.search(r"\b" + re.escape(g) + r"\b", text_of(c))]
            before = score(touched)
            install(g, q)
            after = score(touched)
            keep = after["pass"] - before["pass"] >= 2 and after["wrong"] <= before["wrong"]
            print(f"  {g!r} -> {q!r} ({best[0]}/{len(sample)} agree): {len(touched)} cases, pass {before['pass']}->{after['pass']}, wrong {before['wrong']}->{after['wrong']}: {'kept' if keep else 'rejected'}", flush=True)
            if keep:
                learned.append([g, q])
                LEARNED.write_text(json.dumps(learned, separators=(",", ":")))
            else:
                spot.REWRITE.pop(0)
        print(f"round {r} done: {len(learned)} mappings ({time.time() - t0:.0f}s)", flush=True)
    print("learned", learned)


if __name__ == "__main__":
    main()
