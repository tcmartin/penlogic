"""parse(text): tokens, lemmas, POS, heads and labels."""
import os

from . import tokenise as tok
from . import lemma as lem

HERE = os.path.dirname(os.path.abspath(__file__))
from .config import models_dir
MODELS = models_dir()
_M = {}


def _models():
    if not _M:
        from .tagger import Tagger
        from .parser import Parser
        _M["tagger"] = Tagger.load(os.path.join(MODELS, "tagger"))
        _M["parser"] = Parser.load(os.path.join(MODELS, os.environ.get("NNSTRUCT_PARSER", "parser")))
    return _M


class Word:
    __slots__ = ("i", "form", "lemma", "upos", "xpos", "head", "deprel", "start", "end", "sent", "margin", "ncand", "head2", "deprel2")

    def __init__(self, **k):
        for a in self.__slots__:
            setattr(self, a, k.get(a))

    def __repr__(self):
        return "%d:%s/%s>%d:%s" % (self.i, self.form, self.upos, self.head, self.deprel)

    def as_dict(self):
        return {a: getattr(self, a) for a in self.__slots__}


def verbless_repair(forms, tags, on=True):
    """A sentence tagged without any verb ("The pen cost Kim $2") gets its most plausible
    verb: the first word after a noun phrase that WordNet knows as a verb."""
    up, xp = list(tags[0]), list(tags[1])
    if not on or len(forms) < 3:
        return up, xp
    from .roles import TITLES
    for i in range(len(forms) - 1):
        # a title before a name is part of the name ("Chef Marco cooked ...")
        if forms[i][:1].isupper() and forms[i].lower().rstrip(".") in TITLES and forms[i + 1][:1].isupper() and up[i + 1] in ("PROPN", "NOUN", "X"):
            up[i], xp[i] = "PROPN", "NNP"
    # "Kim has twice as many books as Jo": a have-form tagged AUX with no participle after it is the main verb
    low = [f.lower() for f in forms]
    for k, l in enumerate(low):
        if l in ("has", "have", "had") and up[k] == "AUX" and not any(up[j] == "VERB" for j in range(k + 1, len(forms))):
            up[k], xp[k] = "VERB", {"has": "VBZ", "have": "VBP", "had": "VBD"}[l]
            if not any(x in ("do", "does", "did") for x in low):
                return up, xp
    # "How much did the pen cost?": do-support with no main verb
    # "When did the Berlin Wall fall?": a do-question ends in its main verb
    if forms[-1] == "?" and len(forms) >= 4 and any(l in ("do", "does", "did") for l in low[:4]):
        from . import wordnet as wn
        d = min(k for k, l in enumerate(low) if l in ("do", "does", "did"))
        last = len(forms) - 2
        if last > d + 1 and up[last] != "VERB" and low[last].isalpha() and wn.morphy(low[last], "v") and \
                not any(up[k] == "VERB" and k > d + 1 and k < last and not forms[k][:1].isupper() for k in range(len(forms))):
            for k in range(d + 1, last):
                if up[k] == "VERB":
                    up[k], xp[k] = ("PROPN", "NNP") if forms[k][:1].isupper() else ("NOUN", "NN")
            up[last], xp[last] = "VERB", "VB"
            up[d] = "AUX"
            return up, xp
        if last > d + 1 and up[last] == "VERB" and up[d] == "VERB" and low[last].isalpha() and \
                wn.morphy(low[last], "v") == low[last]:
            up[d], xp[d] = "AUX", xp[d]       # "How many rolls did the shelter get?": 'did' is the auxiliary
            return up, xp
    if any(u == "VERB" for u, l in zip(up, low) if l not in ("do", "does", "did")) or not any(l in ("do", "does", "did") for l in low):
        if any(u in ("VERB", "AUX") for u in up):
            return up, xp
    else:
        from . import wordnet as wn
        d = max(k for k, l in enumerate(low) if l in ("do", "does", "did"))
        for i in range(d + 2, len(forms)):
            lw = low[i]
            if up[i] in ("NOUN", "ADJ", "PROPN", "ADV") and lw.isalpha() and wn.morphy(lw, "v") and (
                    up[i - 1] in ("NOUN", "PROPN", "PRON") or low[i - 1] in ("he", "she", "they", "it", "we", "you", "i")):
                up[i], xp[i] = "VERB", "VB"
                up[d], xp[d] = "AUX", xp[d]
                return up, xp
        return up, xp
    from . import wordnet as wn
    for i in range(1, len(forms)):
        lw = forms[i].lower()
        if up[i] in ("NOUN", "PROPN", "ADJ") and up[i - 1] in ("NOUN", "PROPN", "PRON") and lw.isalpha() and wn.morphy(lw, "v"):
            up[i] = "VERB"
            xp[i] = "VBZ" if lw.endswith("s") and wn.morphy(lw, "v") != lw else "VBD"
            break
    return up, xp


def parse_words(sents_forms, spans=None, repair=False):
    """Tag, lemmatise and parse pre-tokenised sentences (lists of word forms)."""
    m = _models()
    P = m["parser"]
    if getattr(P, "joint", False):
        tags, cands = m["tagger"].tag_many(sents_forms, top3=True)
    else:
        tags, cands = m["tagger"].tag_many(sents_forms), None
    joint = [[u + "|" + x for u, x in zip(up, xp)] for up, xp in tags]
    margins = None
    alts = None
    if cands is not None:
        heads, labs, jt = P.parse_many(sents_forms, joint, cands=cands)
        margins = list(getattr(P, "last_margins", []) or [])
        alts = list(getattr(P, "last_alt", []) or [])
        if getattr(P, "use_joint_tags", os.environ.get("NNSTRUCT_JOINT_TAGS") == "1"):
            tags = [([t.split("|")[0] for t in tt], [t.split("|")[1] for t in tt]) for tt in jt]
        if repair:
            fixed = [verbless_repair(f, t, True) for f, t in zip(sents_forms, tags)]
            redo = [k for k, (a, b) in enumerate(zip(tags, fixed)) if a != b]
            tags = fixed
            if redo:
                sub = [[u + "|" + x for u, x in zip(*tags[k])] for k in redo]
                h2, l2 = P.parse_many([sents_forms[k] for k in redo], sub, cands=[[[t, None, None] for t in x] for x in sub])[:2]
                for j, k in enumerate(redo):
                    heads[k], labs[k] = h2[j], l2[j]
    else:
        tags = [verbless_repair(f, t, repair) for f, t in zip(sents_forms, tags)]
        joint = [[u + "|" + x for u, x in zip(up, xp)] for up, xp in tags]
        heads, labs = P.parse_many(sents_forms, joint)
    out = []
    for k, forms in enumerate(sents_forms):
        up, xp = tags[k]
        ws = []
        for i, f in enumerate(forms):
            a, b = spans[k][i] if spans else (None, None)
            ws.append(Word(i=i + 1, form=f, lemma=lem.lemmatise(f, xp[i], up[i]), upos=up[i], xpos=xp[i],
                           head=heads[k][i], deprel=labs[k][i], start=a, end=b, sent=k,
                           margin=margins[k] if margins else None,
                           ncand=sum(c is not None for c in cands[k][i]) if cands else None,
                           head2=alts[k][0][i] if alts else None, deprel2=alts[k][1][i] if alts else None))
        out.append(ws)
    return out


def parse(text, repair=False):
    """Tokenise, tag, lemmatise and parse raw text. Returns a list of sentences,
    each a list of Word (1-based i; head 0 = root). repair=True gives a verbless sentence its
    most plausible verb (used for frames; off for treebank-style parsing, where verbless
    fragments are common)."""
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
    return parse_words(forms, spans, repair=repair)


def to_conllu(sents):
    lines = []
    for s in sents:
        for w in s:
            lines.append("\t".join([str(w.i), w.form, w.lemma, w.upos, w.xpos, "_", str(w.head), w.deprel, "_", "_"]))
        lines.append("")
    return "\n".join(lines) + "\n"
