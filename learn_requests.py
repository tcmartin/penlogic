"""Which sentences of a long message does the answer depend on? Label them on dev-train, then learn a classifier.

    python3 learn_requests.py label OUT.jsonl      self-labelling (slow: runs the grammar on sentence subsets)
    python3 learn_requests.py prune OUT.jsonl       shrinks each labelled subset to a minimal one
    python3 learn_requests.py fit OUT.jsonl         writes section RQ of tables.txt (then run build_tables.py)

Labels: for a single-turn dev-train case, the candidate sentences are those the grammar would read as request
text (asks.context says None). A sentence subset is fed to the grammar by hiding the others; backward
elimination from the full set, then forward selection from the empty set, looks for the smallest subset whose
reply contains the gold answer. The chosen sentences are labelled 1, the others 0; cases no subset solves are
not labelled. The classifier is an averaged perceptron over cheap features (asks.rqf); at run time (asks.pick)
the sentences it scores above zero are fed to the grammar when the whole message fails.
"""
import json, os, random, re, sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("PYTHONHASHSEED", "0")


def run(case, allow):
    import asks, dev_eval
    ctx = asks.context
    seen = []

    def context(s):
        v = ctx(s)
        if v is None:
            seen.append(s)
            if allow is not None and s not in allow:
                return "hidden"
        return v
    asks.context = context
    try:
        r, text = dev_eval.run_case(case)
    finally:
        asks.context = ctx
    parts = max(sum(p.lower() in text.lower() for p in (a if isinstance(a, list) else [a])) for a in case["expect"])
    return (100 if r == "pass" else 0) + (0 if r == "refuse" else parts), list(dict.fromkeys(seen))


def label(case):
    best, cand = run(case, None)
    if best >= 100 or len(cand) < 2 or len(cand) > 16:
        return None
    full = list(cand)
    cur = list(full)
    for _ in range(min(6, len(full) - 1)):   # backward: drop the sentence whose removal helps most
        trials = [(run(case, set(cur) - {s})[0], s) for s in cur]
        sc, s = max(trials)
        if sc < best:
            break
        best, cur = sc, [x for x in cur if x != s]
        if best >= 100:
            return full, cur
    cur, best = [], 0
    for _ in range(4):                       # forward: add the sentence that helps most
        trials = [(run(case, set(cur) | {s})[0], s) for s in full if s not in cur]
        if not trials:
            break
        sc, s = max(trials)
        if sc <= best:
            break
        best, cur = sc, cur + [s]
        if best >= 100:
            return full, cur
    return None


def main_label(out):
    cases = [c for c in json.load(open(HERE / "dev/dev_cases.json")) if c["split"] == "train" and len([t for t in c["turns"] if not t.startswith("@tool")]) == 1]
    k, n = map(int, os.environ.get("SHARD", "0/1").split("/"))
    cases = cases[k::n]
    with open(out, "a") as f:
        done = {json.loads(l)["turns"][0] for l in open(out)} if os.path.exists(out) and os.path.getsize(out) else set()
        for c in cases:
            if c["turns"][0] in done:
                continue
            r = label(c)
            f.write(json.dumps({"style": c["style"], "turns": c["turns"], "cands": r and r[0], "need": r and r[1]}) + "\n")
            f.flush()


def main_prune(out):
    """Shrink each labelled subset to a minimal one: drop a sentence while the reply still passes."""
    rows = [json.loads(l) for l in open(out)]
    for x in rows:
        if not x["cands"]:  # a case the whole message already answers labels itself too
            s, c = run({"turns": x["turns"], "expect": EXP[x["turns"][0]]}, None)
            if s >= 100 and 1 < len(c) <= 16:
                x["cands"], x["need"] = c, list(c)
    for x in rows:
        if x["cands"] and len(x["need"]) > 1:
            case = {"turns": x["turns"], "expect": x.get("expect") or EXP[x["turns"][0]]}
            for s in list(x["need"]):
                if len(x["need"]) > 1 and run(case, set(x["need"]) - {s})[0] >= 100:
                    x["need"].remove(s)
    open(out, "w").write("".join(json.dumps(x) + "\n" for x in rows))


EXP = {c["turns"][0]: c["expect"] for c in json.load(open(HERE / "dev/dev_cases.json"))}


def main_fit(out, epochs=20):
    import asks
    data = []
    for l in open(out):
        x = json.loads(l)
        if x["cands"]:
            n = len(x["cands"])
            data += [(asks.rqf(s, i, n), s in x["need"]) for i, s in enumerate(x["cands"])]
    print(len(data), "labelled sentences,", sum(y for _, y in data), "needed")
    from collections import Counter
    cnt = Counter(k for f, _ in data for k in f)
    data = [([k for k in f if cnt[k] >= MINF], y) for f, y in data]  # rare features (one-off first words) are dropped
    w = train(data, epochs)
    acc = sum((sum(w.get(k, 0) for k in f) > 0) == y for f, y in data) / len(data)
    print("training accuracy", round(acc, 3), w)
    txt = (HERE / "tables.txt").read_text()
    w["t"] = T   # margin: only sentences scored below -T are dropped (chosen end to end on dev-train: 0, 2, 4)
    txt = re.sub(r"\n=RQ\n.*?(?=\n=|\Z)", "", txt, flags=re.S).rstrip("\n") + "\n=RQ\n" + "\n".join(f"{k}\t{v}" for k, v in sorted(w.items())) + "\n"
    (HERE / "tables.txt").write_text(txt)


MINF, T = 3, 2


def train(data, epochs):
    w, tot, t = {}, {}, 0
    rng = random.Random(0)
    for _ in range(epochs):
        rng.shuffle(data)
        for f, y in data:
            t += 1
            if (sum(w.get(k, 0) for k in f) > 0) != y:
                for k in f:
                    w[k] = w.get(k, 0) + (1 if y else -1)
                    tot[k] = tot.get(k, 0) + t * (1 if y else -1)
    avg = {k: round(w[k] - tot[k] / (t + 1), 2) for k in w}
    return {k: v for k, v in avg.items() if abs(v) >= 0.05}


if __name__ == "__main__":
    {"label": main_label, "prune": main_prune, "fit": main_fit}[sys.argv[1]](sys.argv[2])
