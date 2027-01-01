"""Small WordNet 3.0 reader (from the NLTK zip): morphy, lemma lookup, first-sense
lexicographer class, and membership in a few broad noun categories via hypernyms.

Derived tables are cached in models/wn.json.gz so runtime never touches the zip."""
import gzip
import json
import os
import zipfile

ZIP = "/srv/ai/datasets/nlp/nltk/wordnet.zip"
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "wn.json.gz")
POS = {"n": "noun", "v": "verb", "a": "adj", "r": "adv"}
# broad categories: name -> (lemma, sense index) of the anchor synset
ANCHORS = {
    "person": ("person", 0), "organization": ("organization", 0), "group": ("social_group", 0),
    "location": ("location", 0), "structure": ("structure", 0), "time": ("time_period", 0),
    "timeunit": ("time_unit", 0), "day": ("day", 3), "event": ("event", 0),
    "money": ("monetary_unit", 0), "currency": ("money", 1), "measure": ("unit_of_measurement", 0),
    "food": ("food", 0), "food2": ("food", 1), "animal": ("animal", 0), "plant": ("plant", 1),
    "artifact": ("artifact", 0), "instrumentality": ("instrumentality", 0), "container": ("container", 0),
    "vehicle": ("vehicle", 0), "substance": ("substance", 0), "body": ("body_part", 0),
    "document": ("document", 0), "communication": ("communication", 1), "abstraction": ("abstraction", 5),
}
DETACH = {
    "n": [("s", ""), ("ses", "s"), ("xes", "x"), ("zes", "z"), ("ches", "ch"), ("shes", "sh"), ("men", "man"), ("ies", "y")],
    "v": [("s", ""), ("ies", "y"), ("es", "e"), ("es", ""), ("ed", "e"), ("ed", ""), ("ing", "e"), ("ing", "")],
    "a": [("er", ""), ("est", ""), ("er", "e"), ("est", "e")],
    "r": [],
}
_T = [None]


def _build():
    z = zipfile.ZipFile(ZIP)
    rd = lambda n: z.read("wordnet/" + n).decode("latin-1").splitlines()
    lexnames = [l.split()[1] for l in rd("lexnames")]
    out = {"lex": lexnames, "idx": {}, "exc": {}, "ncat": {}, "vframe": {}}
    data = {}
    for p, name in POS.items():
        for l in rd("data." + name):
            if l.startswith("  "):
                continue
            f = l.split(" | ")[0].split()
            off, lexf, wcnt = f[0], int(f[1]), int(f[3], 16)
            k = 4 + 2 * wcnt
            pcnt = int(f[k])
            ptrs = [(f[k + 1 + 4 * i], f[k + 2 + 4 * i]) for i in range(pcnt)]
            words = [f[4 + 2 * i].lower() for i in range(wcnt)]
            data[(p, off)] = (lexf, ptrs, words)
        idx = {}
        for l in rd("index." + name):
            if l.startswith("  "):
                continue
            f = l.split()
            ncnt = int(f[2]); pc = int(f[3])
            offs = f[6 + pc:6 + pc + ncnt]
            idx[f[0]] = offs
        out["idx"][p] = {w: [data[(p if p != "a" else p, o)][0] if (p, o) in data else -1 for o in offs[:3]] for w, offs in idx.items()}
        try:
            for l in rd(name + ".exc"):
                f = l.split()
                if len(f) >= 2:
                    out["exc"].setdefault(p, {})[f[0]] = f[1]
        except KeyError:
            pass
        if p == "n":
            nidx = idx
    # adjective satellites live in data.adj with ss_type s: handled (same file)
    # noun categories: hypernym closure of the first three senses
    anchor_off = {}
    for cat, (lem, k) in ANCHORS.items():
        offs = nidx.get(lem, [])
        if len(offs) > k:
            anchor_off[offs[k]] = cat
    memo = {}

    def cats(off, depth=0):
        if off in memo:
            return memo[off]
        memo[off] = set()
        res = set()
        if off in anchor_off:
            res.add(anchor_off[off])
        d = data.get(("n", off))
        if d and depth < 30:
            for sym, o in d[1]:
                if sym in ("@", "@i"):
                    res |= cats(o, depth + 1)
        memo[off] = res
        return res

    for w, offs in nidx.items():
        c1 = sorted(cats(offs[0])) if offs else []
        c2 = sorted(set().union(*[cats(o) for o in offs[1:3]])) if len(offs) > 1 else []
        out["ncat"][w] = [c1, [c for c in c2 if c not in c1]]
    return out


def tables():
    if _T[0] is None:
        if os.path.exists(CACHE):
            _T[0] = json.load(gzip.open(CACHE, "rt"))
        else:
            _T[0] = _build()
            os.makedirs(os.path.dirname(CACHE), exist_ok=True)
            json.dump(_T[0], gzip.open(CACHE, "wt"))
    return _T[0]


def has(word, pos):
    return word.replace(" ", "_") in tables()["idx"][pos]


def morphy(word, pos):
    """WordNet lemma of word for pos in n/v/a/r, or None."""
    t = tables()
    w = word.lower()
    exc = t["exc"].get(pos, {})
    if w in exc:
        return exc[w]
    if w in t["idx"][pos]:
        return w
    for suf, rep in DETACH[pos]:
        if w.endswith(suf) and len(w) > len(suf) + 1:
            b = w[: len(w) - len(suf)] + rep
            if b in t["idx"][pos]:
                return b
    return None


def lexname(word, pos, sense=0):
    t = tables()
    s = t["idx"][pos].get(word.lower().replace(" ", "_"))
    if not s or len(s) <= sense or s[sense] < 0:
        return None
    return t["lex"][s[sense]]


def lexnames(word, pos):
    t = tables()
    s = t["idx"][pos].get(word.lower().replace(" ", "_"), [])
    return [t["lex"][x] for x in s if x >= 0]


def categories(noun, all_senses=False):
    """Broad categories of a noun lemma: first sense (and the next two if all_senses)."""
    c = tables()["ncat"].get(noun.lower().replace(" ", "_"))
    if not c:
        return set()
    return set(c[0]) | (set(c[1]) if all_senses else set())
