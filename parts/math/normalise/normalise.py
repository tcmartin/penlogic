"""Map varied wording onto canonical wording, without a neural network.

API (for the maths solver, the PenLogic parser and the shared workspace):

    from normalise import normalise
    text2, confidence = normalise(text, domain="gsm")

A domain is a model file normalise/models/<domain>.json learned from pairs of
(varied text, canonical text) that say the same thing:
  1. IBM Model 1 word translation tables in both directions (EM), then word alignments
     kept where both directions agree (intersection), grown to neighbours;
  2. phrase pairs (up to 3 words each side) consistent with the alignments, counted;
     a rule "varied phrase -> canonical phrase" is kept when it is seen often enough and
     is the usual translation;
  3. a word trigram model of canonical text (interpolated, add-k smoothed) scores
     candidate outputs; a monotone beam search picks, at each position, either to copy
     the word or to apply a rule.
Numbers and capitalised names are never changed. Confidence is the share of the output's
trigram log-probability gain over the input, squashed to [0, 1] (0 = nothing changed).

Nothing here is specific to maths: the domain's pairs and canonical text decide what it
learns. Rules can be reweighted by a task reward (see reweight()).

CLI:
  normalise.py train DOMAIN PAIRS.jsonl CANON.txt     (pairs: {"src": varied, "tgt": canonical})
  normalise.py apply DOMAIN "some text"
"""
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
TOK = re.compile(r"\$?\d+(?:,\d\d\d)*(?:\.\d+)?%?|[A-Za-z]+(?:'[a-z]+)?|[^\sA-Za-z\d]")


def tokens(text):
    return TOK.findall(text)


def keep(tok):
    """Tokens the normaliser must copy: numbers, names (capitalised, not sentence-initial words)."""
    return bool(re.match(r"\$?\d", tok)) or tok in ("$", "%")


NAMES = set()   # filled from the domain model: words that are names in canonical text


def norm_tok(tok, first):
    if keep(tok):
        return "<NUM>"
    if tok[:1].isupper() and ((not first and tok.lower() not in COMMON_CAP) or tok.lower() in NAMES):
        return "<NAME>"
    return tok.lower()


COMMON_CAP = {"i", "the", "if", "how", "what", "he", "she", "they", "it", "a", "an", "on", "in", "at", "after", "each"}


def abstract(text):
    """Lower-cased tokens with numbers and names replaced by placeholders, plus the originals."""
    toks = tokens(text)
    out = []
    first = True
    for t in toks:
        out.append(norm_tok(t, first))
        first = t in (".", "?", "!")
    return out, toks


# --------------------------------------------------------------------------- IBM Model 1

def ibm1(pairs, iters=5):
    """t[f][e] = p(f | e) for pairs (e_tokens, f_tokens); e gets a NULL word."""
    t = defaultdict(lambda: defaultdict(float))
    fvocab = {w for _, f in pairs for w in f}
    init = 1.0 / max(1, len(fvocab))
    for _ in range(iters):
        count = defaultdict(lambda: defaultdict(float))
        total = defaultdict(float)
        for e, f in pairs:
            ee = e + ["<NULL>"]
            for fw in f:
                z = sum(t[fw].get(ew, init) for ew in ee)
                for ew in ee:
                    c = t[fw].get(ew, init) / z
                    count[fw][ew] += c
                    total[ew] += c
        t = defaultdict(lambda: defaultdict(float))
        for fw, d in count.items():
            for ew, c in d.items():
                t[fw][ew] = c / total[ew]
    return t


def align(e, f, t):
    """For each f position, the best e position (or None)."""
    out = []
    for fw in f:
        best, bj = t[fw].get("<NULL>", 0.0), None
        for j, ew in enumerate(e):
            p = t[fw].get(ew, 0.0)
            if p > best:
                best, bj = p, j
        out.append(bj)
    return out


def sym_align(src, tgt, t_s_given_t, t_t_given_s):
    """Intersection of both directions, grown to adjacent links in the union."""
    a1 = align(tgt, src, t_s_given_t)          # src pos -> tgt pos
    a2 = align(src, tgt, t_t_given_s)          # tgt pos -> src pos
    union = {(i, j) for i, j in enumerate(a1) if j is not None} | {(i, j) for j, i in enumerate(a2) if i is not None}
    inter = {(i, j) for i, j in enumerate(a1) if j is not None and a2[j] == i}
    links = set(inter)
    changed = True
    while changed:
        changed = False
        for (i, j) in list(union - links):
            if any((i + di, j + dj) in links for di in (-1, 0, 1) for dj in (-1, 0, 1)):
                si = {jj for ii, jj in links if ii == i}
                tj = {ii for ii, jj in links if jj == j}
                if not si or not tj:
                    links.add((i, j))
                    changed = True
    return links


def phrases(src, tgt, links, maxlen=3):
    out = []
    by_i = defaultdict(list)
    by_j = defaultdict(list)
    for i, j in links:
        by_i[i].append(j)
        by_j[j].append(i)
    for i1 in range(len(src)):
        for i2 in range(i1, min(len(src), i1 + maxlen)):
            js = [j for i in range(i1, i2 + 1) for j in by_i.get(i, ())]
            if not js:
                continue
            j1, j2 = min(js), max(js)
            if j2 - j1 >= maxlen:
                continue
            if any(not (i1 <= i <= i2) for j in range(j1, j2 + 1) for i in by_j.get(j, ())):
                continue
            s = tuple(src[i1:i2 + 1])
            g = tuple(tgt[j1:j2 + 1])
            if s != g and "<NUM>" not in s and "<NAME>" not in s and "<NUM>" not in g and "<NAME>" not in g:
                out.append((s, g))
    return out


# --------------------------------------------------------------------------- trigram LM

class LM:
    def __init__(self, counts=None):
        self.c = counts or {"1": {}, "2": {}, "3": {}, "n": 0}

    @staticmethod
    def train(sentences):
        c1, c2, c3 = Counter(), Counter(), Counter()
        n = 0
        for s in sentences:
            w = ["<s>", "<s>"] + s + ["</s>"]
            for k in range(2, len(w)):
                c1[w[k]] += 1
                c2[w[k - 1] + " " + w[k]] += 1
                c3[w[k - 2] + " " + w[k - 1] + " " + w[k]] += 1
                n += 1
        ctx2 = Counter()
        for k, v in c2.items():
            ctx2[k.split(" ")[0]] += v
        ctx3 = Counter()
        for k, v in c3.items():
            ctx3[" ".join(k.split(" ")[:2])] += v
        return LM({"1": dict(c1), "2": dict(c2), "3": dict(c3), "c2": dict(ctx2), "c3": dict(ctx3), "n": n})

    def logp(self, a, b, w):
        c = self.c
        v = len(c["1"]) + 1
        p1 = (c["1"].get(w, 0) + 0.1) / (c["n"] + 0.1 * v)
        cb = c["c2"].get(b, 0)
        p2 = c["2"].get(b + " " + w, 0) / cb if cb else 0.0
        cab = c["c3"].get(a + " " + b, 0)
        p3 = c["3"].get(a + " " + b + " " + w, 0) / cab if cab else 0.0
        return math.log(0.6 * p3 + 0.3 * p2 + 0.1 * p1)

    def score(self, words):
        w = ["<s>", "<s>"] + words
        return sum(self.logp(w[k - 2], w[k - 1], w[k]) for k in range(2, len(w)))


# --------------------------------------------------------------------------- model

class Model:
    def __init__(self, rules, lm, lm_weight=1.0, rule_weight=1.0, names=(), word_bonus=1.5):
        self.names = set(names)
        self.word_bonus = word_bonus
        self.rules = rules              # {src phrase (tuple): [(tgt phrase tuple, logp, weight)]}
        self.lm = lm
        self.lm_weight = lm_weight
        self.rule_weight = rule_weight
        self.maxlen = max((len(k) for k in rules), default=1)

    def save(self, path):
        json.dump({"rules": [[list(k), [[list(t), lp, w] for t, lp, w in v]] for k, v in self.rules.items()],
                   "lm": self.lm.c, "lm_weight": self.lm_weight, "rule_weight": self.rule_weight,
                   "names": sorted(self.names), "word_bonus": self.word_bonus}, open(path, "w"))

    @staticmethod
    def load(path):
        if not os.path.exists(path) and os.path.exists(path + ".gz"):
            import gzip
            d = json.load(gzip.open(path + ".gz", "rt"))
        else:
            d = json.load(open(path))
        rules = {tuple(k): [(tuple(t), lp, w) for t, lp, w in v] for k, v in d["rules"]}
        return Model(rules, LM(d["lm"]), d.get("lm_weight", 1.0), d.get("rule_weight", 1.0), d.get("names", ()),
                     d.get("word_bonus", 1.5))

    def decode(self, words, beam=8):
        """Monotone beam over positions: copy a word, or rewrite a phrase by a rule."""
        lm = self.lm
        # hypothesis: (score, out words, rules used)
        hyps = {0: [(0.0, [], [])]}
        n = len(words)
        for i in range(n):
            for sc, out, used in hyps.get(i, []):
                cands = [(i + 1, [words[i]], None, 0.0)]
                for L in range(1, self.maxlen + 1):
                    key = tuple(words[i:i + L])
                    for tgt, lp, w in self.rules.get(key, ()):
                        cands.append((i + L, list(tgt), (key, tgt), self.rule_weight * (lp + w)))
                for j, add, rule, rs in cands:
                    o2 = out + add
                    ctx = ["<s>", "<s>"] + out
                    lmd = 0.0
                    for w_ in add:
                        lmd += lm.logp(ctx[-2], ctx[-1], w_) + self.word_bonus
                        ctx.append(w_)
                    hyps.setdefault(j, []).append((sc + self.lm_weight * lmd + rs, o2, used + ([rule] if rule else [])))
            if i + 1 in hyps:
                best = {}
                for h in hyps[i + 1]:
                    k = tuple(h[1][-2:])
                    if k not in best or h[0] > best[k][0]:
                        best[k] = h
                hyps[i + 1] = sorted(best.values(), key=lambda h: -h[0])[:beam]
        fin = hyps.get(n, [(0.0, words, [])])
        return fin[0]


_MODELS = {}


def load_model(domain):
    if domain not in _MODELS:
        _MODELS[domain] = Model.load(os.path.join(HERE, "models", domain + ".json"))
    return _MODELS[domain]


def normalise(text, domain="gsm", return_rules=False):
    """Return (canonical text, confidence in [0, 1]). Numbers and names are copied through."""
    m = load_model(domain)
    NAMES.clear(); NAMES.update(m.names)
    absw, orig = abstract(text)
    sc, out, used = m.decode(absw)
    if not used:
        return (text, 0.0, []) if return_rules else (text, 0.0)
    # put numbers and names back in order
    fill = [o for a, o in zip(absw, orig) if a in ("<NUM>", "<NAME>")]
    k = 0
    words = []
    first = True
    for w in out:
        if w in ("<NUM>", "<NAME>") and k < len(fill):
            words.append(fill[k]); k += 1
        else:
            words.append(w.capitalize() if first and w.isalpha() else w)
        first = w in (".", "?", "!")
    s = ""
    for w in words:
        if s and not re.match(r"^[.,?!;:%)]$", w) and not s.endswith(("$", "(")):
            s += " "
        s += w
    gain = m.lm.score(out) / max(1, len(out)) - m.lm.score(absw) / max(1, len(absw))
    conf = 1 - math.exp(-max(0.0, gain))
    return (s, conf, used) if return_rules else (s, conf)


def reweight(domain, rewards, step=0.5):
    """Task reward: rewards maps (src phrase, tgt phrase) -> summed reward; adjusts rule weights."""
    m = load_model(domain)
    for key, lst in m.rules.items():
        m.rules[key] = [(t, lp, w + step * rewards.get((key, t), 0.0)) for t, lp, w in lst]
    m.save(os.path.join(HERE, "models", domain + ".json"))


def train(domain, pair_file, canon_file, min_count=2, min_p=0.25):
    pairs = [json.loads(l) for l in open(pair_file)]
    data = []
    for p in pairs:
        s, _ = abstract(p["src"])
        t, _ = abstract(p["tgt"])
        data.append((s, t))
    t_s = ibm1([(t, s) for s, t in data])       # p(src word | tgt word)
    t_t = ibm1([(s, t) for s, t in data])       # p(tgt word | src word)
    counts = defaultdict(Counter)
    for s, t in data:
        links = sym_align(s, t, t_s, t_t)
        for sp, tp in phrases(s, t, links):
            counts[sp][tp] += 1
    rules = {}
    for sp, c in counts.items():
        tot = sum(c.values()) + sum(1 for s, _ in data for k in range(len(s)) if tuple(s[k:k + len(sp)]) == sp) * 0
        tot = sum(c.values())
        for tp, n in c.most_common(3):
            if n >= min_count and n / tot >= min_p:
                rules.setdefault(sp, []).append((tp, math.log(n / tot), 0.0))
    canon = [abstract(l)[0] for l in open(canon_file) if l.strip()]
    lm = LM.train(canon)
    m = Model(rules, lm)
    os.makedirs(os.path.join(HERE, "models"), exist_ok=True)
    m.save(os.path.join(HERE, "models", domain + ".json"))
    return len(rules)


STOP = {"the", "a", "an", "of", "to", "in", "on", "at", "for", "and", "then", "by", "with", "is", "are", "was",
        "were", "be", "that", "this", "it", "he", "she", "they", "his", "her", "their", "its", ",", ".", "?", "!",
        "has", "have", "had", "do", "does", "did", "will", "would", "some", "all", "there", "so", "as", "up",
        "out", "over", "just", "also", "from", "into", "each", "per", "total"}


def refine(domain, canon_file):
    """Post-process a trained domain: learn the domain's names; drop rules that touch names
    or delete content words (the trigram model otherwise likes short outputs)."""
    names = Counter()
    low = Counter()
    for line in open(canon_file):
        toks = tokens(line)
        first = True
        for t in toks:
            if t.isalpha():
                if t[:1].isupper() and not first:
                    names[t.lower()] += 1
                elif t.islower():
                    low[t] += 1
            first = t in (".", "?", "!")
    nameset = {w for w, c in names.items() if c >= 1 and low[w] <= c // 4}
    m = load_model(domain)
    m.names = nameset
    keep_rules = {}
    dropped = 0
    for src, lst in m.rules.items():
        if any(w in nameset for w in src):
            dropped += 1
            continue
        out = []
        for tgt, lp, w in lst:
            if any(x in nameset for x in tgt):
                continue
            lost = [x for x in src if x not in tgt and x not in STOP and x.isalpha()]
            if lost and len(tgt) < len(src):
                continue            # deleting a content word
            out.append((tgt, lp, w))
        if out:
            keep_rules[src] = out
        else:
            dropped += 1
    m.rules = keep_rules
    m.maxlen = max((len(k) for k in keep_rules), default=1)
    m.save(os.path.join(HERE, "models", domain + ".json"))
    return len(keep_rules), dropped, len(nameset)


if __name__ == "__main__":
    if sys.argv[1] == "refine":
        print("rules kept, dropped, names", refine(sys.argv[2], sys.argv[3]))
        sys.exit()
    if sys.argv[1] == "train":
        print("rules", train(sys.argv[2], sys.argv[3], sys.argv[4]))
    elif sys.argv[1] == "apply":
        print(normalise(sys.argv[3], sys.argv[2], return_rules=True))
