"""Why is QA's precision low inside the workspace? Counts only (round nine).

Reruns the development and pool cases in which QA was consulted (stats 'qa' > 0 in TAG's results) and counts
QA's calls by route, question class, answer type and refusal reason, split by whether QA answered and by the
request's final grade. No case text is printed.

    python3 ws/qa_probe.py TAG
"""
import json, os, sys
from collections import Counter
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("PYTHONHASHSEED", "0")
from ws import cases  # noqa: E402
from ws.eval import grade  # noqa: E402
from ws.plan import answer  # noqa: E402

tag = sys.argv[1]
tot = Counter()
by_final = Counter()
for f in sorted((HERE / "results" / "ablate").glob(f"{tag}-*.jsonl")):
    split = f.stem[len(tag) + 1:]
    if "minus" in split or split == "regress":
        continue
    cs = {c.id: c for c in cases.split(split)}
    for l in f.read_text().splitlines():
        r = json.loads(l)
        if not r.get("stats", {}).get("qa"):
            continue
        c = cs[r["id"]]
        text, w = answer(c.text, c.image, c.audio, c.pre)
        g = grade(c, text)
        raw = getattr(w, "withheld", None)
        g_raw = grade(c, raw) if raw else g
        for k, v in w.stats.items():
            if k.startswith("qa"):
                tot[k] += v
        by_final[(g_raw, "qa answered" if w.stats.get("qa_answered") else "qa refused or unused")] += 1
print("QA calls by route / class / type / reason:")
for k, v in sorted(tot.items(), key=lambda t: -t[1]):
    print(f"  {v:4d}  {k}")
print("requests (grade before arbitration, whether QA's answer was used):")
for k, v in by_final.most_common():
    print(f"  {v:4d}  {k}")
