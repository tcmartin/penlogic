"""World knowledge from the local Wikipedia text (read-only), for requests like "which sport is it for?".

The byte LM's training text (nonneural-lm/data/enwiki, 5.4 GB in three shards, one article per
" = Title = " block) has suffix arrays (nonneural-lm/index/enwiki{0,1,2}.sa, uint32). A title is found by
binary search in a few milliseconds without loading anything into memory. From an article's lead
paragraph, simple patterns pull out the facts a question about a pictured thing usually needs:

    kind   "The tench ... is a fresh- and brackish-water fish"      -> fish
    use    "... used for ..."/"designed to ..."                      -> the phrase after it
    sport  the first sport named in the lead                         -> golf
    place  "found in ...", "native to ...", "lives in ..."           -> the phrase after it

This is retrieval over text, like kNN-LM or RETRO (LLM-MECHANISMS.md, mechanism 11), not a model.
Nothing is downloaded and the other project's files are only read.
"""
import re
from functools import lru_cache

D = "/home/trevor/Projects/Research/nonneural-lm/"
SHARDS = [(D + f"data/enwiki/shard{i}.txt", D + f"index/enwiki{i}.sa") for i in range(3)]
_M = None


def _maps():
    global _M
    if _M is None:
        import numpy as np
        _M = []
        for t, s in SHARDS:
            try:
                _M.append((np.memmap(t, dtype=np.uint8, mode="r"), np.memmap(s, dtype=np.uint32, mode="r")))
            except (FileNotFoundError, ValueError):
                pass
    return _M


def _find(text, sa, pat, limit=3):
    lo, hi = 0, len(sa)
    n = len(pat)
    while lo < hi:
        m = (lo + hi) // 2
        p = int(sa[m])
        if bytes(text[p:p + n]) < pat:
            lo = m + 1
        else:
            hi = m
    out = []
    while lo < len(sa) and len(out) < limit:
        p = int(sa[lo])
        if bytes(text[p:p + n]) != pat:
            break
        out.append(p)
        lo += 1
    return out


@lru_cache(256)
def article(title):
    """Lead paragraph(s) of the article with exactly this title, or None."""
    pat = f" = {title} = \n".encode()
    for text, sa in _maps():
        hits = _find(text, sa, pat)
        if hits:
            p = hits[0] + len(pat)
            body = bytes(text[p:p + 4000]).decode("utf8", "ignore")
            body = body.split("\n = ", 1)[0]
            paras = [x.strip() for x in body.split("\n") if x.strip()]
            return " ".join(paras[:2])
    return None


# a label can name an article differently; try these spellings in order
ALIASES = {"English springer": ["English Springer Spaniel"], "chain saw": ["Chainsaw"], "gas pump": ["Fuel dispenser"],
           "cassette player": ["Cassette deck", "Cassette tape"], "church": ["Church (building)", "Church architecture"],
           "garbage truck": ["Garbage truck", "Waste collection vehicle"]}


@lru_cache(256)
def lead(label):
    cands = ALIASES.get(label, []) + [label[:1].upper() + label[1:], label.title(), label]
    for t in cands:
        a = article(t)
        if a:
            return t, a
    return None, None


EXTRA_FORMS = {"English springer": ["springer spaniel", "English Springer Spaniel"], "chain saw": ["chainsaw"],
               "gas pump": ["petrol pump", "fuel pump", "fuel dispenser"], "cassette player": ["cassette deck"],
               "tench": ["Tinca tinca"], "garbage truck": ["refuse truck", "dustcart"]}
SPORTS = ("golf tennis football soccer baseball basketball cricket hockey rugby volleyball badminton skydiving parachuting "
          "skiing swimming cycling boxing bowling archery fishing angling hunting sailing surfing climbing").split()
STOPKIND = set("type kind form part member one name term word game way thing lot number variety piece".split())


def contexts(phrase, limit=60, width=220):
    """Text right after occurrences of `phrase` anywhere in the corpus (all shards), deduplicated."""
    pat = phrase.encode()
    out, seen = [], set()
    for text, sa in _maps():
        for p in _find(text, sa, pat, limit):
            c = bytes(text[p + len(pat):p + len(pat) + width]).decode("utf8", "ignore")
            c = c.split("\n", 1)[0]
            if c not in seen:
                seen.add(c)
                out.append(c)
    return out


def _head(np_text):
    """Head noun of a noun phrase: 'medium-sized breed of gun dog' -> 'dog breed'; 'fresh-water fish' -> 'fish'."""
    s = re.sub(r"\([^)]*\)", "", np_text).strip()
    m = re.match(r"(?:.*?\b)?(breed|species|type|kind|variety|form|genus|family|piece|item) of (?:the |a |an )?([\w\s-]+)", s)
    if m:
        inner = m.group(2).strip().split()
        if not inner:
            return None
        return (inner[-1] + " breed") if m.group(1) == "breed" else inner[-1]
    words = re.findall(r"[A-Za-z-]+", s)
    return words[-1].lower() if words else None


def _vote(vals):
    from collections import Counter
    c = Counter(v for v in vals if v)
    if not c:
        return None, 0
    (v, n), *rest = c.most_common()
    if rest and rest[0][1] == n:
        return None, n                           # readings disagree: no fact
    return v, n


@lru_cache(1)
def _nb():
    import json
    from pathlib import Path
    p = Path(__file__).resolve().parent.parent / "weights-neighbors.json"
    return set(json.loads(p.read_text())) if p.exists() else set()


def _common(w):
    """A common English word (one of the 17k words in the weight-derived neighbour table)."""
    return w in _nb()


@lru_cache(256)
def facts(label):
    """Relation -> value facts about a label, voted over its definitional sentences in the corpus.

    kind: "A <label> is a ... <noun>", "The <label> is a ...", "<Label>s are ..." (head noun, majority vote);
    use: "<label> is used to/for ..."; sport: the sport word most often in sentences that mention the label;
    place: "<label> is found in / lives in / native to ...". An article with the label's title, when the
    corpus has one, adds its lead sentence as one more vote."""
    low = label.lower()
    forms = []
    for f in [label] + ALIASES.get(label, []) + EXTRA_FORMS.get(label, []):
        for g in (f, f.lower(), f[:1].upper() + f[1:].lower()):
            if g not in forms:
                forms.append(g)
    out = {}
    kinds, uses, places = [], [], []
    title, a = lead(label)
    defs = []
    for f in forms:
        for art in ("A ", "An ", "The ", "a ", "an ", "the ", ""):
            for verb in (" is a ", " is an ", " was a ", " are "):
                defs += [verb + c for c in contexts(art + f + verb.rstrip() + " ", 40, 160)] if False else []
    # definitional patterns (suffix-array searches)
    for f in forms:
        for pre in ("A ", "An ", "The ", "a ", "an ", "the ", " "):
            for verb in (" is a ", " is an ", " is the "):
                for c in contexts(pre + f + verb, 40, 160):
                    m = re.match(r"((?:[\w-]+ ){0,6}?[\w-]+?)(?=\s+(?:that|which|who|used|with|for|in|from|made|designed|consisting|where|on)\b|[,.;(]|$)", c)
                    if m:
                        k = _head(m.group(1))
                        if k and k.lower() not in STOPKIND:
                            kinds.append(k.lower())
        for c in contexts(f + " is used to ", 30, 120) + contexts(f + " is used for ", 30, 120) + contexts(f + "s are used to ", 30, 120) \
                + contexts(f + "s are used for ", 30, 120):
            uses.append(re.split(r"[,.;(]", c)[0].strip())
        for c in contexts(f + " is found in ", 30, 120) + contexts(f + "s are found in ", 30, 120) + contexts(f + " lives in ", 30, 120) \
                + contexts(f + " is native to ", 30, 120) + contexts(f + "s live in ", 30, 120):
            places.append(re.split(r"[,.;(]| and ", c)[0].strip())
    if a:
        first = re.split(r"(?<=[a-z0-9)])\.\s", a, 1)[0]
        m = re.search(r"\b(?:is|was|are) (?:a|an|the) ((?:[\w-]+ ){0,6}?[\w-]+?)(?=\s+(?:that|which|who|used|with|for|in|from|of the)\b|[,.;]|$)", first)
        if m and _head(m.group(1)):
            kinds.append(_head(m.group(1)).lower())
    selfw = set(low.split()) | {w.lower() for f in forms for w in f.split()}
    kinds = [k for k in kinds if k not in selfw]
    k, n = _vote(kinds)
    if not k and len(low.split()) > 1 and _common(low.split()[-1]):
        k, n = low.split()[-1], 0                  # a compound name's head noun: "golf ball" is a ball
    if k:
        out["kind"], out["kind_votes"] = k, n
        if k.endswith(" breed"):
            out["breed_of"] = k.split()[0]
    u, nu = _vote(uses)
    if u and nu >= 2:                              # a use needs two agreeing sentences
        out["use"] = u
    pl, npl = _vote(places)
    if pl and npl >= 2:
        out["place"] = pl
    from collections import Counter
    sc = Counter()
    for c in contexts(forms[0] + " ", 200, 200) + contexts(forms[1] + " ", 200, 200):
        for w in re.findall(r"[a-z]+", c.lower()):
            if w in SPORTS:
                sc[w] += 1
    if sc:
        (sp, n), *rest = sc.most_common()
        if n >= 3 and (not rest or n >= 2 * rest[0][1]):
            out["sport"] = sp
    return out


@lru_cache(4096)
def window(phrase, limit=150, before=150, after=250):
    """Text around occurrences of `phrase` (before and after), for co-occurrence scores."""
    pat = phrase.encode()
    out = []
    for text, sa in _maps():
        for p in _find(text, sa, pat, limit):
            out.append(bytes(text[max(0, p - before):p + len(pat) + after]).decode("utf8", "ignore"))
    return tuple(out)


def forms_of(label):
    fs = [label, label.lower(), label[:1].upper() + label[1:]] + ALIASES.get(label, []) + EXTRA_FORMS.get(label, [])
    return list(dict.fromkeys(fs))


@lru_cache(4096)
def support(label, word):
    """How many corpus windows around the label (and its aliases) mention `word` (or its plural)."""
    rx = re.compile(r"\b" + re.escape(word) + r"(?:s|es)?\b", re.I)
    n = 0
    for f in forms_of(label):
        n += sum(1 for c in window(f + " ") if rx.search(c))
    return n


def choose(label, options):
    """The option whose words co-occur most with the label, if it clearly leads: (index, scores) or (None, scores)."""
    from ws.board import words_of
    scores = []
    bags = [[w for w in re.findall(r"[a-z]+", o.lower()) if len(w) > 2 and w not in
             ("something", "thing", "things", "mostly", "used", "some", "kind", "type", "the", "and", "you", "that")] for o in options]
    shared = set.intersection(*(set(b) for b in bags)) if bags else set()
    for b in bags:
        ws = [w for w in b if w not in shared]             # only words that tell the options apart
        scores.append(max((support(label, w) for w in ws), default=0))
    order = sorted(range(len(options)), key=lambda i: -scores[i])
    top = scores[order[0]]
    second = scores[order[1]] if len(order) > 1 else 0
    if top >= 2 and top >= 1.5 * max(second, 1):
        return order[0], scores
    return None, scores
