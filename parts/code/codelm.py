"""A code n-gram model over tokenised Python: a code LM without the network.

Tokens come from Python's tokenizer, normalised so that counts generalise:
keywords, operators, builtins, attribute names and stdlib module names are kept;
other names become V0, V1, ... in order of first appearance (parameters first);
strings become STR (short ones are kept); numbers outside a small set become NUM.
Counts up to order 4 with interpolated absolute discounting (Kneser-Ney style
lower orders). Stored as plain dicts in a pickle.

usage: python3.12 codelm.py build PAIRS.jsonl OUT.pkl [--heldout 2000]
       python3.12 codelm.py eval OUT.pkl FILE.jsonl      bits per token on functions
"""
import builtins
import io
import json
import keyword
import math
import pickle
import random
import sys
import tokenize

KEEP_NUM = {"0", "1", "2", "3", "10", "100", "0.5", "-1"}
BUILT = set(dir(builtins))
STDLIB = set(getattr(sys, "stdlib_module_names", ()))
ORDER = 4
BOS, EOS = "<s>", "</s>"


def tokens(code):
    """Normalised token list of a function's source, or None."""
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return None
    out, names = [], {}
    prev = None
    for t in toks:
        if t.type in (tokenize.COMMENT, tokenize.NL, tokenize.ENCODING, tokenize.ENDMARKER):
            continue
        if t.type == tokenize.NEWLINE:
            out.append("NL")
        elif t.type == tokenize.INDENT:
            out.append("IND")
        elif t.type == tokenize.DEDENT:
            out.append("DED")
        elif t.type == tokenize.NAME:
            s = t.string
            if keyword.iskeyword(s) or s in BUILT or s in STDLIB or prev == ".":
                out.append(s)
            else:
                if s not in names:
                    names[s] = f"V{len(names)}"
                out.append(names[s])
        elif t.type == tokenize.STRING:
            out.append(t.string if len(t.string) <= 4 else "STR")
        elif t.type == tokenize.NUMBER:
            out.append(t.string if t.string in KEEP_NUM else "NUM")
        else:
            out.append(t.string)
        prev = t.string if t.type == tokenize.OP else None
    return out


class NGram:
    def __init__(self, order=ORDER, discount=0.75):
        self.order = order
        self.d = discount
        self.c = [dict() for _ in range(order + 1)]     # c[n][ctx] = {tok: count}
        self.cont = {}                                   # continuation counts for unigrams
        self.vocab = set()

    def add(self, toks):
        seq = [BOS] * (self.order - 1) + toks + [EOS]
        for i in range(self.order - 1, len(seq)):
            w = seq[i]
            self.vocab.add(w)
            for n in range(1, self.order + 1):
                ctx = tuple(seq[i - n + 1:i])
                d = self.c[n].setdefault(ctx, {})
                d[w] = d.get(w, 0) + 1

    def finish(self, prune=1):
        for n in range(1, self.order + 1):
            for ctx, d in self.c[n].items():
                if n == 2:
                    for w in d:
                        self.cont[w] = self.cont.get(w, 0) + 1
        if prune:
            for n in range(3, self.order + 1):
                for ctx in list(self.c[n]):
                    d = {w: k for w, k in self.c[n][ctx].items() if k > prune}
                    if d:
                        self.c[n][ctx] = d
                    else:
                        del self.c[n][ctx]
        self.tot_cont = sum(self.cont.values())
        self.sums = [None] + [{ctx: (sum(d.values()), len(d)) for ctx, d in self.c[n].items()}
                              for n in range(1, self.order + 1)]

    def prob(self, ctx, w):
        p = (self.cont.get(w, 0) + 0.5) / (self.tot_cont + 0.5 * (len(self.vocab) + 1))
        for n in range(2, self.order + 1):
            c = tuple(ctx[len(ctx) - n + 1:]) if n > 1 else ()
            d = self.c[n].get(c)
            if not d:
                continue
            tot, types = self.sums[n][c]
            p = max(d.get(w, 0) - self.d, 0) / tot + (self.d * types / tot) * p
        return p

    def score(self, toks):
        """Total log2 probability and number of predicted tokens."""
        seq = [BOS] * (self.order - 1) + toks + [EOS]
        lp = 0.0
        for i in range(self.order - 1, len(seq)):
            lp += math.log2(self.prob(seq[i - self.order + 1:i], seq[i]))
        return lp, len(seq) - self.order + 1

    def bits_per_token(self, code):
        t = tokens(code)
        if not t:
            return None
        lp, n = self.score(t)
        return -lp / n


def build(pairs, out, heldout=2000, max_funcs=None):
    rows = [json.loads(l) for l in open(pairs)]
    random.Random(0).shuffle(rows)
    test, train = rows[:heldout], rows[heldout:]
    if max_funcs:
        train = train[:max_funcs]
    lm = NGram()
    n = 0
    for r in train:
        t = tokens(r["code"])
        if t and len(t) < 600:
            lm.add(t)
            n += 1
    lm.finish()
    pickle.dump(lm, open(out, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    with open(out + ".heldout.jsonl", "w") as fh:
        for r in test:
            fh.write(json.dumps(r) + "\n")
    print(f"trained on {n} functions; contexts per order:", [len(c) for c in lm.c[1:]])
    evaluate(lm, test)


def evaluate(lm, rows):
    lp = nt = 0
    for r in rows:
        t = tokens(r["code"])
        if not t:
            continue
        a, b = lm.score(t)
        lp += a
        nt += b
    print(f"bits per token {-lp / max(1, nt):.3f} over {nt} tokens")


if __name__ == "__main__":
    if sys.argv[1] == "build":
        mf = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else None
        import codelm  # pickle the class under its module name, not __main__
        codelm.build(sys.argv[2], sys.argv[3], max_funcs=mf)
    else:
        lm = pickle.load(open(sys.argv[2], "rb"))
        evaluate(lm, [json.loads(l) for l in open(sys.argv[3])])
