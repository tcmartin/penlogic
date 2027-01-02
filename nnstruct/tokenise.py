"""UD-style English tokeniser and sentence splitter (rules plus lists learned from train).

tokenise(text) -> list of sentences; each sentence is a list of tokens
  token = {"text": surface, "start": char offset, "end": char offset, "words": [word forms]}
Surface tokens follow UD English: punctuation split off, hyphens split except in listed
prefix words, clitics split into syntactic words (don't -> do n't, Kim's -> Kim 's).
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
from .config import models_dir
DATA = os.path.join(models_dir(), "tokdata.json")
_D = [None]

APOS = "'’`"
CLITIC = re.compile(r"(?i)^(.+?)(n['’]t|['’](?:s|re|ve|ll|d|m))$")
NUM = r"[+-]?(?:\d+/\d+(?![\d/])|(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:%)?|(?<=\$)\.\d+)"
TOKEN = re.compile(r"""
  (?P<url>(?:https?://|www\.)[^\s<>"]+[^\s<>".,;:!?)\]'])
 |(?P<email>[\w.+-]+@[\w-]+(?:\.[\w-]+)+)
 |(?P<time>\d{1,2}:\d{2}(?::\d{2})?(?:[ap]\.?m\.?)?)
 |(?P<num>""" + NUM + r""")
 |(?P<abbr>(?:[A-Za-z]\.){2,}|[A-Za-z]{1,5}\.)
 |(?P<word>[^\W_]+(?:['’][^\W_]+|[.&][^\W_]+|-[^\W_]+)*['’]?)
 |(?P<ell>\.{2,}|…)
 |(?P<dash>-{2,}|—|–)
 |(?P<emo>[:;=8][-o*']?[)(\]\[dDpP/\\|]|<3)
 |(?P<p>[^\w\s])
""", re.X)


def data():
    if _D[0] is None:
        _D[0] = json.load(open(DATA)) if os.path.exists(DATA) else {"mwt": {}, "abbr": [], "hyph": []}
        _D[0]["abbr"] = set(_D[0]["abbr"])
        _D[0]["hyph"] = set(_D[0]["hyph"])
        _D[0]["hpre"] = set(_D[0].get("hpre", []))
        _D[0]["nosplit_set"] = set(_D[0].get("nosplit", []))
    return _D[0]


def learn(sents, path=DATA):
    """Collect the MWT split table, abbreviations and whole hyphenated words from train."""
    from collections import Counter, defaultdict
    mwt = defaultdict(Counter)
    abbr = Counter()
    hy_whole, hy_split = Counter(), Counter()
    single = Counter()
    for s in sents:
        for a, b, surf, _ in s.mwt:
            mwt[surf.lower()][tuple(len(f) for f in s.form[a - 1:b])] += 1
        inmwt = {i for a, b, _, _ in s.mwt for i in range(a - 1, b)}
        for i, f in enumerate(s.form):
            if i not in inmwt:
                single[f.lower()] += 1
        for f in s.form:
            if f.endswith(".") and len(f) > 1 and re.search(r"[A-Za-z]", f) and not re.match(r"^[\w.-]+@", f):
                abbr[f.lower()] += 1
            if re.fullmatch(r"[A-Za-z]+(?:-[A-Za-z]+)+", f):
                hy_whole[f.lower()] += 1
        for m in re.finditer(r"\b[A-Za-z]+(?:-[A-Za-z]+)+\b", s.text):
            if m.group(0) not in s.form:
                hy_split[m.group(0).lower()] += 1
    pre_w, pre_s = Counter(), Counter()
    for w, k in hy_whole.items():
        pre_w[w.split("-")[0]] += k
    for w, k in hy_split.items():
        pre_s[w.split("-")[0]] += k
    hpre = sorted(p for p in pre_w if pre_w[p] >= 2 and pre_w[p] > 2 * pre_s[p])
    d = {"mwt": {w: list(c.most_common(1)[0][0]) for w, c in mwt.items() if sum(c.values()) > single[w]},
         "nosplit": sorted(w for w, c in mwt.items() if sum(c.values()) <= single[w]),
         "abbr": sorted(abbr), "hyph": sorted(w for w in hy_whole if hy_whole[w] > hy_split[w]), "hpre": hpre}
    json.dump(d, open(path, "w"))
    _D[0] = None
    return d


def split_words(tok):
    """Surface token -> syntactic words."""
    d = data()
    low = tok.lower()
    if low in d.get("nosplit_set", ()):
        return [tok]
    if low in d["mwt"]:
        out, i = [], 0
        for n in d["mwt"][low]:
            out.append(tok[i:i + n]); i += n
        return out
    m = CLITIC.match(tok)
    if m and len(m.group(1)) >= 1 and m.group(1)[-1] not in APOS:
        base, cl = m.group(1), m.group(2)
        if cl[0].lower() == "n" and base.lower() in ("ca", "wo", "sha", "ai"):
            return [base, cl]
        return [base, cl]
    if len(tok) > 2 and tok[-1] in APOS and tok[-2] in "sS":   # plural possessive: parents'
        return [tok[:-1], tok[-1]]
    return [tok]


def _raw_tokens(text):
    d = data()
    out = []
    for m in TOKEN.finditer(text):
        kind, t, a = m.lastgroup, m.group(0), m.start()
        if kind == "abbr" and t.lower() not in d["abbr"] and not re.fullmatch(r"(?:[A-Za-z]\.){2,}|[A-Z]\.", t):
            # not a known abbreviation: word + period
            out.append((t[:-1], a, m.end() - 1, "word")); out.append((".", m.end() - 1, m.end(), "p"))
            continue
        if kind == "word":
            if t[-1] in APOS and not (len(t) > 2 and t[-2] in "sS"):
                out.append((t[:-1], a, m.end() - 1, "word")); out.append((t[-1], m.end() - 1, m.end(), "p"))
                continue
            if "-" in t and re.fullmatch(r"(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)-(one|two|three|four|five|six|seven|eight|nine)", t.lower()):
                out.append((t, a, m.end(), "word"))      # "forty-two" is one number word
                continue
            if "-" in t and t.lower() not in d["hyph"] and t.split("-")[0].lower() not in d["hpre"]:
                i = a
                parts = t.split("-")
                for k, p in enumerate(parts):
                    if p:
                        out.append((p, i, i + len(p), "word"))
                    i += len(p)
                    if k < len(parts) - 1:
                        out.append(("-", i, i + 1, "p")); i += 1
                continue
            if "." in t and not re.search(r"\.\w*\.", t) and not t.lower() in d["abbr"] and re.fullmatch(r"[A-Za-z]{2,}\.[A-Z][a-z]+", t):
                j = t.index(".")   # "end.Then" typed without a space
                out.append((t[:j], a, a + j, "word")); out.append((".", a + j, a + j + 1, "p"))
                out.append((t[j + 1:], a + j + 1, m.end(), "word"))
                continue
        out.append((t, a, m.end(), kind))
    return out


ENDP = {".", "!", "?", "...", "…", "!!", "?!"}
CLOSE = {'"', "'", ")", "]", "”", "’", "»"}


def tokenise(text):
    """Split text into sentences of tokens."""
    toks = _raw_tokens(text)
    # merge runs of ! and ? into one token
    merged = []
    for t in toks:
        if merged and t[0] in "!?" and merged[-1][0][-1:] in "!?" and merged[-1][2] == t[1]:
            p = merged[-1]
            merged[-1] = (p[0] + t[0], p[1], t[2], "p")
        else:
            merged.append(t)
    toks = merged
    sents, cur = [], []
    i = 0
    while i < len(toks):
        t = toks[i]
        cur.append(t)
        brk = False
        nxt = toks[i + 1] if i + 1 < len(toks) else None
        gap = text[t[2]:nxt[1]] if nxt else ""
        if t[0] in ENDP or (t[0] == "." and t[3] == "p") or t[0][-1:] in "!?" and t[3] == "p":
            while nxt and nxt[0] in CLOSE and nxt[1] == cur[-1][2]:
                cur.append(nxt); i += 1
                nxt = toks[i + 1] if i + 1 < len(toks) else None
            gap = text[cur[-1][2]:nxt[1]] if nxt else ""
            if nxt is None or (gap and (nxt[0][0].isupper() or nxt[0][0].isdigit() or nxt[0][0] in "\"'“‘([")):
                brk = True
        elif t[3] == "abbr" and nxt is not None and gap and nxt[0][0].isupper() and t[0].lower() not in (
                "mr.", "mrs.", "ms.", "dr.", "st.", "prof.", "gen.", "sen.", "rep.", "gov.", "lt.", "col.", "capt.", "sgt.", "rev.", "jr.", "no.", "vs.", "ft.", "mt.") \
                and len(t[0]) > 2 and re.fullmatch(r"(?:[A-Za-z]\.){2,}|[a-z]+\.", t[0]):
            brk = True    # "in the U.S. The next..." / "etc. Then"
        if nxt is not None and "\n\n" in gap:
            brk = True
        if nxt is not None and "\n" in gap and not brk and (nxt[0][0].isupper() or nxt[0][0] in "-*•"):
            brk = True
        if brk:
            sents.append(cur); cur = []
        i += 1
    if cur:
        sents.append(cur)
    out = []
    for s in sents:
        out.append([{"text": t[0], "start": t[1], "end": t[2], "words": split_words(t[0]) if t[3] == "word" else [t[0]]}
                    for t in s])
    return out


def words(text):
    """Convenience: list of sentences as lists of syntactic word forms."""
    return [[w for t in s for w in t["words"]] for s in tokenise(text)]
