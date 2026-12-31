"""Score the BBH rule solver and PenLogic on the sealed BIG-Bench Hard split.

The split matches replay.py: de-duplicate each task, shuffle with seed "bbh-<task>",
then take every question from index 50 on. No model is run here. Qwen results are
read from saved files that hold hashes and correctness flags only.
"""

import hashlib, json, random, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE / "bbh"))
import solve as rules  # bbh/solve.py
from grade import norm

sys.path.pop(0)
for name in ("solve", "grade"):
    sys.modules.pop(name)
sys.path.insert(0, str(HERE))
import solve as penlogic  # PenLogic's own solver

WORDLISTS = [
    "/usr/share/dict/american-english",
    "/usr/share/dict/cracklib-small",
    "/usr/share/dict/ngerman",
]


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def sealed(path):
    for file in sorted(Path(path).glob("*.json")):
        unique = {}
        for row in json.loads(file.read_text())["examples"]:
            unique.setdefault(row["input"], row["target"])
        questions = list(unique.items())
        random.Random("bbh-" + file.stem).shuffle(questions)
        for i, (q, y) in enumerate(questions[50:], 50):
            yield file.stem, i, q, y


def same(a, y):
    s = y.strip()
    if s and set(s) <= set("[](){}<> "):
        return a.replace(" ", "") == s.replace(" ", "")
    return norm(a) == norm(y)


def pen(q, guess):
    try:
        return penlogic.answer(q, penlogic.COMBINED, guess=guess) or ""
    except Exception:
        return ""


def qwen(name):
    p = HERE / f"qwen_{name}_sealed.jsonl"
    if not p.exists():
        return {}
    return {(r["task"], r["i"]): r for r in map(json.loads, p.open())}


if __name__ == "__main__":
    for w in WORDLISTS:
        print(Path(w).name, digest(Path(w).read_text(encoding="utf8", errors="replace")) if Path(w).exists() else "missing")
    models = {m: qwen(m) for m in ("direct", "cot")}
    by_task, overall = {}, Counter()
    for task, i, q, y in sealed(sys.argv[1]):
        c = by_task.setdefault(task, Counter())
        hits = {
            "rules": same(rules.solve(q), y),
            "penlogic_strict": same(pen(q, False), y),
            "penlogic_guess": same(pen(q, True), y),
        }
        c["n"] += 1
        c.update({k: int(v) for k, v in hits.items()})
        for m, saved in models.items():
            r = saved.get((task, i - 50))
            if r is None:
                continue
            if r["input"] != digest(q) or r["target"] != digest(y):
                raise ValueError(f"Saved {m} row does not match {task}/{i}")
            c[m + "_n"] += 1
            c[m] += r["ok"]
            c[m + "_rules"] += hits["rules"]
            c[m + "_penlogic"] += hits["penlogic_guess"]
    keys = ["n", "rules", "penlogic_strict", "penlogic_guess",
            "direct_n", "direct", "direct_rules", "direct_penlogic",
            "cot_n", "cot", "cot_rules", "cot_penlogic"]
    print("task".ljust(42) + " ".join(k.rjust(8)[:15] for k in keys))
    for task, c in by_task.items():
        overall.update(c)
        print(task.ljust(42) + " ".join(str(c[k]).rjust(8) for k in keys))
    print("total".ljust(42) + " ".join(str(overall[k]).rjust(8) for k in keys))
    for f in ["bbh/solve.py", "bbh/logic.py", "bbh/fuzzy.py", "bbh/knowledge.py", "bbh/grade.py", "solve.py", "sealed_eval.py"]:
        print(f, digest((HERE / f).read_text()))
