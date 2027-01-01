"""Merge the checked development cases into dev_cases.json with style and split.

Cases the checker dropped only because an expected string was a risky substring ("no", "1" inside
"14", "even" inside "seven") come back: dev_eval.py matches whole words on disjoint spans, which removes
that risk. Cases dropped as ambiguous (wording, y as a vowel) stay out.
Split: style "nonnative" is held out entirely (style-held-out); the rest go 80/20 by hash of the turns
into dev-train and dev-check.
"""
import glob, hashlib, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
HELD = "nonnative"
out = []
for f in sorted(glob.glob(f"{HERE}/checked/*.json")):
    name = os.path.basename(f)
    style = name.split(".")[0]
    cases = json.load(open(f))
    if name.endswith(".dropped.json"):
        cases = [c for c in cases if not any(w in c["reason"].lower() for w in ("ambiguous", "vowel"))]
    for c in cases:
        h = int(hashlib.sha1(json.dumps(c["turns"]).encode()).hexdigest(), 16)
        split = "heldout" if style == HELD else ("check" if h % 5 == 0 else "train")
        out.append(dict(style=style, split=split, cat=c["cat"], turns=c["turns"], expect=c["expect"]))
json.dump(out, open(f"{HERE}/dev_cases.json", "w"), indent=0)
from collections import Counter
print(len(out), Counter(c["split"] for c in out), Counter(c["style"] for c in out))
