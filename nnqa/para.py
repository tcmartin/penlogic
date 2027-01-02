"""Paraphrase similarity between words: exact lemma, the weight-derived neighbour table, ConceptNet 5
relations (English edges; includes WordNet synonyms) and morphology. Used to score how well an opening
paragraph restates a question that describes something without naming it (reverse lookups).
"""
import os, re
from functools import lru_cache
from .text import stem, content, soft, STOP

CN_PATH = os.environ.get("NNQA_CONCEPTNET", "/srv/ai/projects/nonneural-qa-index2/conceptnet_en.tsv")
REL_W = {"Synonym": 0.9, "FormOf": 0.9, "SimilarTo": 0.8, "DerivedFrom": 0.75, "EtymologicallyRelatedTo": 0.6,
         "IsA": 0.6, "DefinedAs": 0.7, "MannerOf": 0.6, "RelatedTo": 0.5, "PartOf": 0.4, "HasA": 0.4,
         "HasProperty": 0.4, "MadeOf": 0.4, "AtLocation": 0.35, "UsedFor": 0.35, "CapableOf": 0.35}
_CN = None
_SYN = None


def conceptnet():
    """{(a, b): weight} over stemmed single words, symmetric; antonyms recorded with weight -1."""
    global _CN, _SYN
    if _CN is None:
        _CN, _SYN = {}, {}
        try:
            with open(CN_PATH, encoding="utf8") as f:
                for line in f:
                    p = line.rstrip("\n").split("\t")
                    if len(p) != 4:
                        continue
                    rel, a, b, w = p
                    if " " in a or " " in b:
                        continue
                    a, b = stem(a.lower()), stem(b.lower())
                    if a == b:
                        continue
                    if rel == "Antonym":
                        _CN[(a, b)] = _CN[(b, a)] = -1.0
                        continue
                    s = REL_W.get(rel)
                    if s is None or (rel == "RelatedTo" and float(w) < 1.0):
                        continue
                    for k in ((a, b), (b, a)):
                        if _CN.get(k, 0) >= 0 and s > _CN.get(k, 0):
                            _CN[k] = s
                    if s >= 0.75:
                        _SYN.setdefault(a, []).append(b)
                        _SYN.setdefault(b, []).append(a)
        except OSError:
            pass
    return _CN


def synonyms(w, n=2):
    conceptnet()
    return (_SYN or {}).get(w, [])[:n]


@lru_cache(maxsize=500000)
def sim(a, b):
    if a == b:
        return 1.0
    cn = conceptnet().get((a, b), 0.0)
    if cn < 0:
        return 0.0
    return max(cn, soft(a, b))


SUPER = re.compile(r"\b(\w+est|most|least|first|last|only|oldest|largest|biggest|smallest|highest|longest|tallest|deepest|fastest)\b", re.I)
NOT_SUPER = {"best", "west", "rest", "test", "nest", "interest", "forest", "quest", "guest", "chest", "protest", "harvest",
             "contest", "honest", "modest", "suggest", "request", "arrest", "invest", "digest", "earnest", "everest", "pest"}


def superlatives(text):
    return {m.group(1).lower() for m in SUPER.finditer(text) if m.group(1).lower() not in NOT_SUPER}


def coverage(qterms, weights, passage_text):
    """idf-weighted share of question terms restated in the passage, with paraphrase credit."""
    pt = set(content(passage_text))
    if not qterms or not pt:
        return 0.0
    tot = sum(weights.get(t, 1.0) for t in qterms)
    got = 0.0
    for t in qterms:
        best = 1.0 if t in pt else max((sim(t, x) for x in pt), default=0.0)
        got += weights.get(t, 1.0) * best
    return got / tot


def superlative_match(question, passage_text):
    """1 if every superlative/ordinal in the question is in the passage, 0 if none asked, -1 if one is missing."""
    qs = superlatives(question)
    if not qs:
        return 0.0
    ps = superlatives(passage_text)
    return 1.0 if all(s in ps or any(sim(stem(s), stem(p)) >= 0.8 for p in ps) for s in qs) else -1.0
