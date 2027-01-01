"""parse(text): tokens, lemmas, POS, heads and labels."""
import os

from . import tokenise as tok
from . import lemma as lem

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")
_M = {}


def _models():
    if not _M:
        from .tagger import Tagger
        from .parser import Parser
        _M["tagger"] = Tagger.load(os.path.join(MODELS, "tagger"))
        _M["parser"] = Parser.load(os.path.join(MODELS, os.environ.get("NNSTRUCT_PARSER", "parser")))
    return _M


class Word:
    __slots__ = ("i", "form", "lemma", "upos", "xpos", "head", "deprel", "start", "end", "sent")

    def __init__(self, **k):
        for a in self.__slots__:
            setattr(self, a, k.get(a))

    def __repr__(self):
        return "%d:%s/%s>%d:%s" % (self.i, self.form, self.upos, self.head, self.deprel)

    def as_dict(self):
        return {a: getattr(self, a) for a in self.__slots__}


def parse_words(sents_forms, spans=None):
    """Tag, lemmatise and parse pre-tokenised sentences (lists of word forms)."""
    m = _models()
    tags = m["tagger"].tag_many(sents_forms)
    joint = [[u + "|" + x for u, x in zip(up, xp)] for up, xp in tags]
    heads, labs = m["parser"].parse_many(sents_forms, joint)
    out = []
    for k, forms in enumerate(sents_forms):
        up, xp = tags[k]
        ws = []
        for i, f in enumerate(forms):
            a, b = spans[k][i] if spans else (None, None)
            ws.append(Word(i=i + 1, form=f, lemma=lem.lemmatise(f, xp[i], up[i]), upos=up[i], xpos=xp[i],
                           head=heads[k][i], deprel=labs[k][i], start=a, end=b, sent=k))
        out.append(ws)
    return out


def parse(text):
    """Tokenise, tag, lemmatise and parse raw text. Returns a list of sentences,
    each a list of Word (1-based i; head 0 = root)."""
    sents = tok.tokenise(text)
    forms, spans = [], []
    for s in sents:
        f, sp = [], []
        for t in s:
            a = t["start"]
            for w in t["words"]:
                f.append(w)
                sp.append((t["start"], t["end"]))
        forms.append(f); spans.append(sp)
    return parse_words(forms, spans)


def to_conllu(sents):
    lines = []
    for s in sents:
        for w in s:
            lines.append("\t".join([str(w.i), w.form, w.lemma, w.upos, w.xpos, "_", str(w.head), w.deprel, "_", "_"]))
        lines.append("")
    return "\n".join(lines) + "\n"
