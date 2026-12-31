"""Learn phrase -> operation mappings for spot.py from data (writes learned_cues.json).

    python3 -S learn_cues.py [rounds]

A mapping sends an unfamiliar phrase to the canonical phrase of one operation ("inverted" -> "backwards").
1. Candidates come from the data: content words and word pairs in requests the parser refuses or gets
   wrong (synthetic families, dev-train, train), proposed for an operation when the model-weight word
   neighbours tie them to one of its head words, and never for its antonyms (relations.z).
2. Self-consistency on synthetic instances: put the phrase in place of the canonical one in fresh
   instances of each frame; the mapped parse must execute and agree with the reading through the
   canonical phrase (the generator's answer) on nearly all of them.
3. Counterfactual replay on the real cases that contain the phrase: a mapping is kept only if it adds
   passes and no wrong answers.
Curriculum: round r uses cases with at most r steps; mappings kept in a round stay for the next.
Held-out families of dev/families.json, dev-check and the held-out style are never used here.
"""
import json, os, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("PYTHONHASHSEED", "0")
import spot, dev_eval, learn_eval, mixed_train, gen_families as G
from pipeline import neighbors, anto

# canonical phrase -> head words (the operation's own vocabulary) and the generator operation for self-checks
TARGETS = {"backwards": ("reverse backwards reversed", "rev"), "in capitals": ("capitals uppercase caps capital", "caps"),
           "letters": ("letters characters", "letters"), "vowels": ("vowels vowel", "vowels"), "in words": ("words", "words"),
           "squared": ("square squared", "square"), "doubled": ("double doubled twice", "double"), "halved": ("half halved", "half"),
           "digit sum": ("digits digit", "digits"), "largest": ("largest biggest maximum highest greatest", "max"),
           "smallest": ("smallest minimum lowest least", "min"), "the sum of": ("sum total", "sum"), "first": ("first initial", "first"),
           "last": ("last final", "last"), "weekday": ("weekday", "weekday"), "plus": ("plus add added", None), "minus": ("minus subtract", None),
           "times": ("times multiply multiplied", None), "divided by": ("divide divided", None), "prime": ("prime", None),
           "even": ("even", None), "opposite": ("opposite", None), "means the same as": ("synonym synonymous", None)}
LEARNED = HERE / "learned_cues.json"


def evidence(steps):
    fam = [c for c in json.load(open(HERE / "dev/families.json")) if not c["held"] and c["steps"] <= steps]
    dev = [c for c in json.load(open(HERE / "dev/dev_cases.json")) if c["split"] == "train"]
    tr = [{"turns": c[1], "expect": c[2]} for c in mixed_train.CASES if learn_eval.split_of(c) == "train"]
    return fam + (dev + tr if steps >= 3 else [])


def score(cases):
    return Counter(dev_eval.run_case(c)[0] for c in cases)


WIKI = Path("/home/trevor/Projects/Research/nonneural-lm/data/wikitext103/train.txt")


def wiki_counts(limit=120_000_000):
    """Unigram counts and the counts of word pairs ending in an order/case/form word, from the first part
    of WikiText-103: a prior that keeps natural phrases and drops junk proposals."""
    cache = HERE / "dev/wiki_counts.json"
    if cache.exists():
        d = json.loads(cache.read_text())
        return Counter(d["uni"]), Counter(d["bi"])
    uni, bi = Counter(), Counter()
    with open(WIKI, encoding="utf-8", errors="ignore") as fh:
        text = fh.read(limit).lower()
    for m in re.finditer(r"[a-z]+", text):
        uni[m.group(0)] += 1
    for m in re.finditer(r"\b([a-z]+) (order|case|form|letters|up|out|over|front|count|total)\b", text):
        bi[m.group(0)] += 1
    cache.write_text(json.dumps({"uni": {k: v for k, v in uni.items() if v >= 5}, "bi": {k: v for k, v in bi.items() if v >= 3}}))
    return uni, bi


def candidates(failing):
    """(phrase, canonical) pairs for unfamiliar words in failing requests, tied by word neighbours."""
    ns, cue = neighbors(), spot.ANY
    out = Counter()
    for c in failing:
        text = " ".join(t for t in c["turns"] if not t.startswith("@tool")).lower()
        ws = re.findall(r"[a-z]+", text)
        for i, w in enumerate(ws):
            if len(w) < 4 or w in spot.NOISE or cue.fullmatch(w):
                continue
            for canon, (heads, _) in TARGETS.items():
                for h in heads.split():
                    if (h in ns.get(w, [])[:10] or w in ns.get(h, [])[:10]) and not anto(w, h) and not anto(h, w):
                        if UNI[w] >= 50:
                            out[(w, canon)] += 1
                        if i + 1 < len(ws) and BI[w + " " + ws[i + 1]] >= 5:
                            out[(w + " " + ws[i + 1], canon)] += 1
    return out


def selfcheck(phrase, canon, rng, n=12):
    """Agreement with the canonical reading on fresh synthetic instances of the operation."""
    op = TARGETS[canon][1]
    if op is None:
        return None
    forms = [f for f in G.OPS[op][3] if canon.split()[-1] in f or canon in f]
    if not forms:
        return None
    ok = 0
    for _ in range(n):
        v, _ = G.value(G.OPS[op][0], rng)
        form = rng.choice(forms)
        text = form.format(x=G.show(v, G.OPS[op][0])).replace(canon, phrase, 1)
        if phrase not in text:
            text = text.replace(canon.split()[-1], phrase, 1)
        ans = G.OPS[op][2](v)
        ans = int(ans) if isinstance(ans, float) and ans == int(ans) else ans
        case = {"turns": [rng.choice(G.FRAMES).format(q=text)], "expect": [str(ans).lower() if op == "rev" else str(ans)]}
        ok += dev_eval.run_case(case)[0] == "pass"
    return ok / n


UNI, BI = wiki_counts()


def main():
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    learned = json.loads(LEARNED.read_text()) if LEARNED.exists() else []
    rng = random.Random(3)
    for r in range(1, rounds + 1):
        spot.REWRITE[:0] = [(r"\b" + re.escape(p) + r"\b", c) for p, c in learned if (r"\b" + re.escape(p) + r"\b", c) not in spot.REWRITE]
        cases = evidence(r)
        res = [(c, dev_eval.run_case(c)[0]) for c in cases]
        failing = [c for c, x in res if x != "pass"]
        cands = candidates(failing)
        print(f"round {r}: {len(cases)} cases, {len(failing)} failing, {len(cands)} candidates", flush=True)
        for (p, canon), k in cands.most_common(150):
            if any(p == q for q, _ in learned):
                continue
            sc = selfcheck(p, canon, rng)
            if sc is not None and sc < 0.75:
                print(f"  {p!r} -> {canon!r}: self-check {sc:.2f}, rejected")
                continue
            touched = [c for c in cases if re.search(r"\b" + re.escape(p) + r"\b", " ".join(c["turns"]).lower())]
            before = score(touched)
            rule = (r"\b" + re.escape(p) + r"\b", canon)
            spot.REWRITE.insert(0, rule)
            after = score(touched)
            keep = after["pass"] > before["pass"] and after["wrong"] <= before["wrong"]
            print(f"  {p!r} -> {canon!r}: self-check {sc}, {len(touched)} cases, pass {before['pass']}->{after['pass']}, wrong {before['wrong']}->{after['wrong']}: {'kept' if keep else 'rejected'}", flush=True)
            if keep:
                learned.append([p, canon])
            else:
                spot.REWRITE.remove(rule)
        LEARNED.write_text(json.dumps(learned, separators=(",", ":")))
    print("learned", learned)


if __name__ == "__main__":
    main()
