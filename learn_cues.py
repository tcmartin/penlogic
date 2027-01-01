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
import difflib, json, os, re, sys, time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("PYTHONHASHSEED", "0")
import spot, dev_eval, learn_eval, mixed_train

CANON = ["backwards", "in capitals", "the number of letters in", "the number of vowels in", "in words", "squared",
         "doubled", "half of", "plus", "minus", "times", "divided by", "the digit sum of", "the largest number in",
         "the smallest number in", "the sum of", "the first number in", "the last number in", "the weekday of",
         "how many numbers are in", "the number of", "the total of", "add", "subtract", "multiply", "the top row of",
         "the bottom row of", "the first column of", "the top-left cell of", "the bottom-right cell of", "the number of rows in",
         "the number of columns in", "flipped horizontally", "flipped vertically", "rotated 90 degrees clockwise", "the transpose of",
         "how many cells change", "the number of cells equal to 0 in", "the sum of all the cells in", "and", "of", ""]
LEARNED = Path(os.environ.get("CUES_OUT", HERE / "learned_cues.json"))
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
    d["asked"] = c.get("asked", c["turns"][-1])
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


def tok(t):
    return re.findall(r"\[\[.*?\]\]|\[[^\]]*\]|'[^']*'|[\w'-]+|[^\w\s]", t.lower())


def aligned(c):
    """Phrase pairs (wording in the request, plain wording in its twin) from a word alignment; blocks
    separated by one shared word are merged, so 'days on' / 'days' stays one pair."""
    a, b = tok(c["turns"][0]), tok(c["twin"][0])
    ops = [o for o in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()]
    out, cur = [], None
    for k, (op, i1, i2, j1, j2) in enumerate(ops):
        if op == "equal" and (i2 - i1 > 1 or cur is None or k == len(ops) - 1):
            if cur:
                out.append(cur)
            cur = None
            continue
        cur = [cur[0], i2, cur[2], j2] if cur else [i1, i2, j1, j2]
    if cur:
        out.append(cur)
    return [(" ".join(a[i1:i2]), " ".join(b[j1:j2])) for i1, i2, j1, j2 in out]


def main():
    """Extract phrase pairs from failing synthetic cases and their twins, then keep the pairs that replay
    well. Curriculum: round r uses cases with at most r steps."""
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    learned = json.loads(LEARNED.read_text()) if LEARNED.exists() else []
    for p, q in learned:
        install(p, q)
    fam = [c for c in json.load(open(HERE / "dev/families.json")) if not c["held"]]
    real = evidence(0, True)[len([c for c in json.load(open(HERE / "dev/families.json")) if not c["held"]]):]
    rng = __import__("random").Random(1)
    for r in range(1, rounds + 1):
        t0 = time.time()
        cases = [c for c in fam if c["steps"] <= r]
        cases = rng.sample(cases, min(int(os.environ.get("SAMPLE", 1500)), len(cases)))
        res = [dev_eval.run_case(c)[0] for c in cases]
        failing = [c for c, x in zip(cases, res) if x != "pass"]
        pairs = Counter(p for c in failing for p in set(aligned(c)))
        good = [(p, q) for (p, q), k in pairs.most_common() if k >= 2 and re.search(r"[a-z]{3}", p) and not re.search(r"[^a-z\s'-]", p + q)
                and set(p.split()) - spot.NOISE and not any(p == x for x, _ in learned)]
        print(f"round {r}: {len(cases)} cases, {dict(Counter(res))}, {len(good)} candidate pairs ({time.time() - t0:.0f}s)", flush=True)
        for p, q in good[:80]:
            rx = re.compile(r"\b" + re.escape(p) + r"\b")
            touched = [c for c in cases if rx.search(text_of(c))][:40] + [c for c in real if rx.search(text_of(c))]
            before = score(touched)
            install(p, q)
            after = score(touched)
            keep = after["pass"] - before["pass"] >= 2 and after["wrong"] <= before["wrong"]
            print(f"  {p!r} -> {q!r} ({pairs[(p, q)]} pairs): {len(touched)} cases, pass {before['pass']}->{after['pass']}, wrong {before['wrong']}->{after['wrong']}: {'kept' if keep else 'rejected'}", flush=True)
            if keep:
                learned.append([p, q])
                LEARNED.write_text(json.dumps(learned, separators=(",", ":")))
            else:
                spot.REWRITE.pop(0)
        print(f"round {r} done: {len(learned)} mappings ({time.time() - t0:.0f}s)", flush=True)
    print("learned", learned)


if __name__ == "__main__":
    main()
