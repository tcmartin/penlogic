"""Refusal counts by category for a scored set, without printing any case text (round nine).

For each refused case: its skill combination, where it failed (which stage of the pipeline), and the form of
the clause that was left unread (question word, imperative, statement, condition, ...), classified by code.
Only counts are printed.

    python3 ws/refusal_report.py TAG SPLIT
"""
import json, re, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))


def form(clause):
    c = clause.strip().lower()
    if re.match(r"(?:if|when|suppose|assume|say)\b", c):
        return "condition"
    if re.match(r"how (?:many|much)\b", c):
        return "how-many question"
    if re.match(r"(?:what|which|who|where|when|why|how)\b", c):
        return "wh question"
    if re.match(r"(?:is|are|does|do|did|can|could|will|would|was|were|has|have)\b", c):
        return "yes/no question"
    if re.match(r"(?:my|our|i|i'm|we|he|she|they|it|there|this|that|the|a|an|each|every)\b", c) or re.search(r"\b(?:is|are|was|were|has|have|costs?|weighs?)\b", c[:40]):
        return "statement"
    return "instruction"


def stage(r):
    t = [x for x in r["trace"] if x[0] in ("fail", "error", "arbiter")]
    if not t:
        return "other"
    k, msg = t[-1][0], str(t[-1][1])
    if k == "arbiter":
        return "arbiter veto"
    if k == "error":
        return "error"
    if msg.startswith("unresolved: "):
        return "clause unread"
    if "label" in msg:
        return "photo label refused"
    if "program" in msg:
        return "no program fits"
    return "other failure: " + re.sub(r"[^a-z ]", "", msg.lower())[:25]


def main(tag, split):
    rows = [json.loads(l) for l in open(HERE / "results" / "ablate" / f"{tag}-{split}.jsonl")]
    from ws import cases
    mods = {c.id: "+".join(sorted(set(c.mods))) for c in cases.split(split)}
    ref = [r for r in rows if r["grade"] == "refuse"]
    print(f"{split}: {len(rows)} cases, {len(ref)} refused")
    for name, key in (("skills", lambda r: mods[r["id"]]), ("stage", stage),
                      ("unread clause form", lambda r: next((form(str(x[1])[12:]) for x in r["trace"]
                                                            if x[0] == "fail" and str(x[1]).startswith("unresolved: ")), "-")),
                      ("skill x form", lambda r: mods[r["id"]].split("+")[0] + " / " + next((form(str(x[1])[12:]) for x in r["trace"]
                                                  if x[0] == "fail" and str(x[1]).startswith("unresolved: ")), "-"))):
        print(f"  by {name}:")
        for k, n in Counter(key(r) for r in ref).most_common(12):
            print(f"    {n:4d}  {k}")
    per_skill = Counter()
    for r in ref:
        for m in mods[r["id"]].split("+"):
            per_skill[m] += 1
    print("  refused cases involving each skill:", dict(per_skill.most_common()))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
