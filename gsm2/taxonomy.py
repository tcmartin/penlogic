"""Label dev-train problems by the capabilities their worked solution needs.

Labels come from the gold program (steps, reused values, constants) and from cue
phrases in the text. A problem can have several labels; 'primary' is the first
match in PRIORITY order, i.e. the hardest missing piece.
"""
import collections, json, re, sys
sys.path.insert(0, "gsm2")
from data import load
from gold import to_program, show

UNIT_CONST = {60, 7, 24, 12, 52, 100, 1000, 30, 365}
def labels(x):
    prob, prog = to_program(x["question"], x["solution"])
    q = x["question"].lower()
    L = []
    if prog is None:
        return ["unparsed_solution"], prob, prog
    leaves = []
    def walk(t):
        if t[0] in ("Q", "R", "C"): leaves.append(t)
        elif t[0] == "neg": walk(t[1])
        else: walk(t[1]); walk(t[2])
    for p in prog: walk(p)
    qs = [l[1] for l in leaves if l[0] == "Q"]
    cs = [float(l[1]) for l in leaves if l[0] == "C"]
    nq = len(prob["quants"])
    if re.search(r"\b(originally|initially|at first|in the beginning|to begin with|start(ed)? with)\b", q) and re.search(r"how (many|much)", q.split(".")[-1] + q):
        L.append("backward/unknown-start")
    if re.search(r"\bif\b.*\b(how many|how much)\b.*\?", q) and False: pass
    if any(c in (2, 3, 4) for c in cs) and re.search(r"\b(both|each of|twins|pair|round trip|back|twice|three|four)\b", q) is None:
        L.append("implicit count (world knowledge)")
    if any(c in UNIT_CONST for c in cs) and re.search(r"\b(hour|minute|week|day|year|month|dozen|cent|second)", q):
        L.append("unit conversion constant")
    if "%" in q or "percent" in q:
        L.append("percent")
    if re.search(r"\b(half|third|quarter|fourth|fifth|\d+/\d+)\b", q):
        L.append("fraction")
    if re.search(r"\b(times as (many|much)|twice as|half as|times (more|less|fewer)|more than|less than|fewer than|older than|younger than|longer than|shorter than|taller than|cheaper than)\b", q):
        L.append("comparison")
    if re.search(r"\b(per|each|every|an hour|a day|a week|a month|a year|an? (pound|ounce|kilogram|mile|gallon|piece|item|unit))\b", q):
        L.append("rate/each")
    if re.search(r"\b(left|remain|remaining|rest|still)\b", q):
        L.append("remainder")
    if len(qs) != len(set(qs)):
        L.append("value used twice")
    if nq - len(set(qs)) > 0:
        L.append("unused text number")
    if len(prog) >= 4:
        L.append("4+ steps")
    if any(c not in UNIT_CONST and c not in (1, 2, 3, 4, 0.01, 0.5) for c in cs):
        L.append("other constant")
    if re.search(r"\baverage\b", q): L.append("average")
    return L, prob, prog

if __name__ == "__main__":
    items = load("train")
    import random
    random.Random(0).shuffle(items)
    old = {}
    sample = items[:200]
    C = collections.Counter(); P = collections.Counter()
    PRIORITY = ["unparsed_solution", "backward/unknown-start", "implicit count (world knowledge)", "unit conversion constant",
                "other constant", "percent", "fraction", "comparison", "value used twice", "unused text number",
                "rate/each", "remainder", "average", "4+ steps"]
    out = []
    for x in sample:
        L, prob, prog = labels(x)
        for l in L: C[l] += 1
        prim = next((p for p in PRIORITY if p in L), "plain 1-3 step arithmetic")
        P[prim] += 1
        out.append({"id": x["id"], "labels": L, "primary": prim, "nsteps": len(prog) if prog else None,
                    "prog": " ".join(show(s) for s in prog) if prog else None})
    print("labels (multi):"); [print("  %-34s %3d" % kv) for kv in C.most_common()]
    print("primary:"); [print("  %-34s %3d" % kv) for kv in P.most_common()]
    json.dump(out, open("gsm2/results/taxonomy200.json", "w"), indent=0)
    if len(sys.argv) > 1:
        for x, o in list(zip(sample, out))[:int(sys.argv[1])]:
            print("\n#", o["id"], o["primary"], o["labels"]); print(x["question"]); print("  ->", o["prog"], "=", x["answer"])
