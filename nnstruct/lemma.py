"""Lemmatiser: train-set table, then suffix edit rules learned per XPOS, then WordNet."""
import json
import os
from collections import Counter, defaultdict

from . import wordnet as wn

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "lemma.json")
WNPOS = {"N": "n", "V": "v", "J": "a", "R": "r"}
_M = [None]


def _edit(form, lemma):
    """Edit script: (chars to strip from end of lowercase form, string to append)."""
    f, l = form.lower(), lemma.lower()
    k = 0
    while k < min(len(f), len(l)) and f[k] == l[k]:
        k += 1
    return (len(f) - k, l[k:])


def learn(sents, path=PATH):
    table = defaultdict(Counter)
    rules = defaultdict(Counter)
    for s in sents:
        for f, l, x, u in zip(s.form, s.lemma, s.xpos, s.upos):
            table[f.lower() + "\t" + x][l if u == "PROPN" or l != l.lower() else "=" + l.lower()] += 1
            e = _edit(f, l)
            for k in range(1, 6):
                if len(f) > k:
                    rules[x + "\t" + f.lower()[-k:]][json.dumps(e)] += 1
    m = {"table": {k: c.most_common(1)[0][0] for k, c in table.items()},
         "rules": {k: c.most_common(1)[0][0] for k, c in rules.items() if sum(c.values()) >= 3}}
    json.dump(m, open(path, "w"))
    _M[0] = None
    return m


def model():
    if _M[0] is None:
        _M[0] = json.load(open(PATH))
    return _M[0]


def lemmatise(form, xpos, upos=None):
    m = model()
    v = m["table"].get(form.lower() + "\t" + xpos)
    if v is not None:
        return v[1:] if v.startswith("=") else v
    if upos == "PROPN" or xpos in ("NNP", "NNPS"):
        return form
    if upos == "NUM" or xpos == "CD":
        return form.lower() if form.isalpha() else form
    low = form.lower()
    p = WNPOS.get(xpos[:1])
    if p:
        w = wn.morphy(low, p)
        if w and (xpos in ("NNS", "VBD", "VBN", "VBZ", "VBG", "JJR", "JJS", "RBR", "RBS") and w != low or
                  xpos in ("NN", "VB", "VBP", "JJ", "RB")):
            return w.replace("_", " ")
    for k in range(5, 0, -1):
        r = m["rules"].get(xpos + "\t" + low[-k:])
        if r:
            strip, add = json.loads(r)
            if strip < len(low):
                return low[: len(low) - strip] + add
    return low
