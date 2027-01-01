"""Word relations from WordNet (round 4; /srv/ai/datasets/nlp/nltk/wordnet.zip, approved by Trevor).

Each relation maps a single-word lemma to one single-word answer, taken from the word's most frequent sense
(WordNet lists senses by frequency) and, among several answers, the most frequent lemma. Variants (first sense
vs. any sense, one or two hypernym steps) are separate relations, so the examples can choose between them.
Built once and cached in data/wordnet_rel.json.
"""
import json, os
from functools import lru_cache

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "data", "wordnet_rel.json")
NLTK_DATA = os.path.join(ROOT, "data", "nltk_data")


def _wn():
    import nltk
    if NLTK_DATA not in nltk.data.path:
        nltk.data.path.insert(0, NLTK_DATA)
    from nltk.corpus import wordnet as wn
    return wn


def _single(name):
    return name.isalpha() and "_" not in name and len(name) <= 16


def _best_lemma(lemmas, exclude):
    c = [(l.count(), l.name()) for l in lemmas if _single(l.name()) and l.name().lower() != exclude]
    return max(c)[1] if c else None


def build():
    wn = _wn()
    R = {k: {} for k in ("hypernym", "hypernym2", "hyponym", "synonym", "antonym", "part_of", "has_part", "member_of",
                         "has_member", "substance_of", "deriv_noun", "deriv_verb", "deriv_adj", "adverb_of", "adj_of_adverb",
                         "category", "entails", "cause", "similar", "attribute")}
    words = set()
    for s in wn.all_synsets():
        for l in s.lemmas():
            if _single(l.name()):
                words.add(l.name().lower())
    for w in sorted(words):
        syns = wn.synsets(w)
        if not syns:
            continue
        s0 = syns[0]

        def put(rel, val):
            if val and val.lower() != w:
                R[rel].setdefault(w, val.lower())

        hy = s0.hypernyms() or s0.instance_hypernyms()
        if hy:
            put("hypernym", _best_lemma(hy[0].lemmas(), w))
            hy2 = hy[0].hypernyms()
            if hy2:
                put("hypernym2", _best_lemma(hy2[0].lemmas(), w))
        ho = s0.hyponyms()
        if ho:
            put("hyponym", _best_lemma([l for h in ho for l in h.lemmas()], w))
        put("synonym", _best_lemma(s0.lemmas(), w) or (_best_lemma(syns[1].lemmas(), w) if len(syns) > 1 else None))
        for s in syns[:3]:
            for l in s.lemmas():
                if l.name().lower() == w:
                    for a in l.antonyms():
                        if _single(a.name()):
                            put("antonym", a.name())
                    for d in l.derivationally_related_forms():
                        if _single(d.name()):
                            pos = d.synset().pos()
                            put({"n": "deriv_noun", "v": "deriv_verb", "a": "deriv_adj", "s": "deriv_adj"}.get(pos, "deriv_noun"), d.name())
                    for p in l.pertainyms():
                        if _single(p.name()):
                            put("adj_of_adverb" if s.pos() == "r" else "attribute", p.name())
        for rel, fn in (("part_of", "part_holonyms"), ("has_part", "part_meronyms"), ("member_of", "member_holonyms"),
                        ("has_member", "member_meronyms"), ("substance_of", "substance_holonyms"), ("category", "topic_domains"),
                        ("entails", "entailments"), ("cause", "causes"), ("similar", "similar_tos"), ("attribute", "attributes")):
            xs = getattr(s0, fn)()
            if xs:
                put(rel, _best_lemma([l for x in xs[:2] for l in x.lemmas()], w))
    # adverb forms: adjective -> adverb through the adverbs' pertainyms
    for s in wn.all_synsets("r"):
        for l in s.lemmas():
            for p in l.pertainyms():
                if _single(p.name()) and _single(l.name()):
                    R["adverb_of"].setdefault(p.name().lower(), l.name().lower())
    R = {k: v for k, v in R.items() if len(v) >= 20}
    json.dump(R, open(CACHE, "w"))
    return R


@lru_cache(None)
def relations():
    if os.path.exists(CACHE):
        return json.load(open(CACHE))
    return build()
