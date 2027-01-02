"""Text utilities: tokens, light stemming, stopwords, sentence split, idf, neighbour soft-match."""
import json, math, os, re, unicodedata
from functools import lru_cache

STOP = set("""a an the and or but if of at by for with about to from in on is are was were be been being am it its this
that these those as which who whom whose what when where why how he she they them his her hers their theirs him we us
our you your i me my do does did done have has had having not no nor so than too very can could will would shall should
may might must also into over under such there here then some any all each both other more most only own same just s t
up down out off again further once because while during before after above below between through against until de
one ones many much whats whos""".split())

QWORDS = set("what which who whom whose when where why how name list give tell explain describe define".split())


def fold(s):
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c))


def stem(w):
    n = len(w)
    if n <= 3 or not w.isalpha():
        return w
    if w.endswith("ies") and w[-4] not in "ea":
        return w[:-3] + "y"
    if w.endswith("es") and w[-3] not in "aeo":
        return w[:-1]
    if w.endswith("s") and w[-2] not in "us":
        return w[:-1]
    return w


_tok = re.compile(r"[a-z0-9]+")


@lru_cache(maxsize=200000)
def _words(s):
    return tuple(_tok.findall((fold(s) if not s.isascii() else s).lower()))


def words(s):
    return list(_words(s))


@lru_cache(maxsize=200000)
def _content(s):
    return tuple(stem(w) for w in _words(s) if w not in STOP and (len(w) > 1 or w.isdigit()))


def content(s):
    """Stemmed content tokens (no stopwords, no single letters)."""
    return list(_content(s))


_sent = re.compile(r"(?<=[.!?])[\"')\]]?\s+(?=[A-Z0-9\"'(])")
_abbr = re.compile(r"\b(?:[A-Z]|Mr|Mrs|Ms|Dr|St|Mt|Jr|Sr|No|vs|Co|Inc|Ltd|Gen|Col|Lt|Sgt|Capt|Rev|Prof|Fr|c|ca|approx|U\.S|e\.g|i\.e|etc|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.$")


BOILER = re.compile(r"^(Wikifunctions has a function|Unsolved problem in|Wikimedia Commons has media|Wikiquote has quotations|"
                    r"Wikisource has original|Wiktionary|This article is about|For other uses|Not to be confused with|"
                    r"Listen to this article|This audio file was created)", re.I)


def sentences(text):
    text = text.replace("[update]", "").replace("[citation needed]", "")
    out = []
    for para in text.split("\n"):
        para = para.strip()
        if not para:
            continue
        parts = _sent.split(para)
        buf = ""
        for p in parts:
            buf = (buf + " " + p).strip() if buf else p
            if _abbr.search(buf):
                continue
            out.append(buf)
            buf = ""
        if buf:
            out.append(buf)
    return [x for x in out if not BOILER.match(x)]


class IDF:
    """idf from the index's document frequencies (cached)."""

    def __init__(self, server):
        self.s = server
        self.cache = {}

    def __call__(self, toks):
        miss = [t for t in set(toks) if t not in self.cache]
        if miss:
            N, df = self.s.df(" ".join(miss))
            for t in miss:
                d = df.get(t, 0)
                self.cache[t] = math.log(1 + (N - d + 0.5) / (d + 0.5))
        return {t: self.cache[t] for t in toks}


# ---- weight-derived neighbour table (PenLogic, read from Qwen/Glimmer embedding weights)
_NB = None
NB_PATH = "/home/trevor/Projects/Research/penlogic/weights/neighbors.json"


def neighbours():
    global _NB
    if _NB is None:
        _NB = {}
        try:
            raw = json.load(open(NB_PATH))
        except Exception:
            raw = {}
        for w, lst in raw.items():
            sw = stem(w.lower())
            d = _NB.setdefault(sw, {})
            for v, s in lst:
                sv = stem(v.lower())
                if sv != sw and s >= 0.3:
                    d[sv] = max(d.get(sv, 0), float(s))
    return _NB


# antonyms must never count as soft matches ("born" vs "died")
_ANT = None


def antonyms():
    global _ANT
    if _ANT is None:
        _ANT = set()
        for p in ("/home/trevor/Projects/Research/penlogic/learn/relations.txt",):
            try:
                sec = None
                for line in open(p):
                    line = line.strip()
                    if line.startswith("="):
                        sec = line[1:]
                        continue
                    if sec == "ant" and line:
                        ws = [stem(w) for w in line.split()]
                        for a in ws:
                            for b in ws:
                                if a != b:
                                    _ANT.add((a, b))
            except Exception:
                pass
    return _ANT


def soft(a, b):
    """Similarity of two stemmed tokens: 1 exact, neighbour weight, 0 otherwise."""
    if a == b:
        return 1.0
    if (a, b) in antonyms():
        return 0.0
    nb = neighbours()
    s = max(nb.get(a, {}).get(b, 0.0), nb.get(b, {}).get(a, 0.0))
    if s == 0 and len(a) > 4 and len(b) > 4 and (a.startswith(b[:5]) and b.startswith(a[:5])):
        s = 0.6  # shared 5-letter prefix: crude morphological match (invent/invention)
    return s
