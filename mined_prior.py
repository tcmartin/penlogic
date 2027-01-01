"""Word -> operation counts from the mined corpus, for the naive-Bayes prior (prior.py).

Each mined function is a document: its description words and the search
operations its code uses (prior.code_features). The counts are stored once and
added to the prior at load time with a weight (mined code is not benchmark-style
code, so one mined document counts less than one MBPP solution).

usage: python3.12 mined_prior.py build PAIRS.jsonl[,PAIRS2] OUT.pkl
       python3.12 mined_prior.py eval OUT.pkl WEIGHT     dev mean ROC AUC of the op ranking
"""
import collections
import json
import math
import pickle
import sys

import prior
import tasks


def build(paths, out):
    c = {"n": 0, "op_n": collections.Counter(), "w_n": collections.Counter(), "wo": collections.Counter()}
    seen = set()
    for p in paths.split(","):
        for line in open(p):
            r = json.loads(line)
            if r["body_hash"] in seen:
                continue
            seen.add(r["body_hash"])
            try:
                fs, _ = prior.code_features(r["code"])
            except Exception:
                continue
            if not fs:
                continue
            ws = prior.doc_words(r["desc"], r["name"])
            c["n"] += 1
            c["op_n"].update(fs)
            c["w_n"].update(ws)
            for w in ws:
                for f in fs:
                    c["wo"][(w, f)] += 1
    pickle.dump(c, open(out, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    print("documents", c["n"], "words", len(c["w_n"]), "pairs", len(c["wo"]))


def auc(scores, pos):
    p = [s for o, s in scores.items() if o in pos]
    n = [s for o, s in scores.items() if o not in pos]
    if not p or not n:
        return None
    return sum((a > b) + 0.5 * (a == b) for a in p for b in n) / (len(p) * len(n))


def evaluate(path, weight):
    P = prior.Prior.load()
    if weight > 0:
        P.add_counts(path, weight)
    res = []
    for t in tasks.load("humaneval") + tasks.load("mbpp"):
        if t.split != "dev":
            continue
        code = t.prompt + t._reference if t.bench == "humaneval" else t._reference
        pos = prior.code_features(code)[0]
        ws = prior.doc_words(t.description, t.name)
        pr = P.probs(ws, exclude=f"{t.bench}/{t.task_id}")
        a = auc({o: math.log(v / (1 - v + 1e-9)) for o, v in pr.items()}, pos)
        if a is not None:
            res.append(a)
    print(f"weight {weight}: dev mean AUC {sum(res) / len(res):.4f} over {len(res)} tasks")


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2], sys.argv[3])
    else:
        for w in sys.argv[3].split(","):
            evaluate(sys.argv[2], float(w))
