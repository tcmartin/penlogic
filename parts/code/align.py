"""Phrase -> code-fragment alignments, IBM Model 1 style, from the mined corpus.

Source side: description words (prior.words). Target side: the content tokens of
the code (codelm.tokens minus placeholders and punctuation): builtins, methods and
attributes, keywords, operators. EM estimates t(fragment | word) with a NULL word.

At answer time it gives p(code fragments | description) like a translation
model: the ranker feature `align_lift` is the mean over a candidate's fragments
of log p(f | description) - log p(f), i.e. how much the description explains the
code beyond how common the fragments are.

usage: python3.12 align.py train PAIRS.jsonl[,..] OUT.pkl [--iters 5] [--max 150000]
       python3.12 align.py show OUT.pkl word [word ...]
"""
import collections
import json
import math
import pickle
import random
import re
import sys

import codelm
import prior

SKIP = {"NL", "IND", "DED", "STR", "NUM", "(", ")", "[", "]", "{", "}", ",", ":", ".", "=", "def", "return",
        "<s>", "</s>", "self", "None", "True", "False", "0", "1"}


def fragments(code):
    t = codelm.tokens(code)
    if not t:
        return []
    return sorted({x for x in t if x not in SKIP and not re.fullmatch(r"V\d+", x) and not x.startswith(("'", '"'))})


class Model1:
    def __init__(self):
        self.t = {}        # word -> {frag: prob}
        self.pf = {}       # frag -> unigram prob

    def p(self, f, words):
        s = self.t.get("<null>", {}).get(f, 0.0)
        k = 1
        for w in words:
            d = self.t.get(w)
            if d is not None:
                s += d.get(f, 0.0)
                k += 1
        return s / k

    def lift(self, code, words):
        fs = fragments(code)
        if not fs:
            return None
        tot = 0.0
        for f in fs:
            p = max(self.p(f, words), 1e-6)
            tot += math.log(p) - math.log(self.pf.get(f, 1e-6))
        return tot / len(fs)


def train(paths, out, iters=5, max_pairs=150000):
    rows = []
    seen = set()
    for p in paths.split(","):
        for line in open(p):
            r = json.loads(line)
            if r["body_hash"] in seen:
                continue
            seen.add(r["body_hash"])
            rows.append(r)
    random.Random(0).shuffle(rows)
    rows = rows[:max_pairs]
    data = []
    fcount = collections.Counter()
    for r in rows:
        ws = sorted(prior.words(r["desc"], r["name"]))[:25]
        fs = fragments(r["code"])[:40]
        if ws and fs:
            data.append((ws + ["<null>"], fs))
            fcount.update(fs)
    tot = sum(fcount.values())
    # uniform start over co-occurring pairs
    t = collections.defaultdict(dict)
    for ws, fs in data:
        for w in ws:
            d = t[w]
            for f in fs:
                d[f] = 1.0
    for it in range(iters):
        cnt = collections.defaultdict(lambda: collections.defaultdict(float))
        for ws, fs in data:
            for f in fs:
                z = sum(t[w].get(f, 0.0) for w in ws)
                if z <= 0:
                    continue
                for w in ws:
                    v = t[w].get(f, 0.0)
                    if v:
                        cnt[w][f] += v / z
        t = collections.defaultdict(dict)
        for w, d in cnt.items():
            s = sum(d.values())
            t[w] = {f: v / s for f, v in d.items() if v / s >= 1e-4}
        print("iteration", it + 1, "words", len(t), flush=True)
    m = Model1()
    m.t = {w: dict(sorted(d.items(), key=lambda kv: -kv[1])[:60]) for w, d in t.items()}
    m.pf = {f: c / tot for f, c in fcount.items()}
    pickle.dump(m, open(out, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    print("pairs", len(data), "fragments", len(fcount))


if __name__ == "__main__":
    if sys.argv[1] == "train":
        import align
        it = int(sys.argv[sys.argv.index("--iters") + 1]) if "--iters" in sys.argv else 5
        mx = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else 150000
        align.train(sys.argv[2], sys.argv[3], it, mx)
    else:
        m = pickle.load(open(sys.argv[2], "rb"))
        for w in sys.argv[3:]:
            print(w, [(f, round(p, 3)) for f, p in list(m.t.get(w, {}).items())[:8]])
