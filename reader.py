"""Rank evidence sentences and extract a short summary. No model runtime dependencies."""

import re, math, json
from collections import Counter
from functools import lru_cache
from pathlib import Path

STOP = set(
    """a an and are as at be been being by can could did do does for from had has have he her here him his how i if in into is it its me of on or our please should so some that the their them there these they this those to us was we were what when where which who why will with would you your about tell give explain describe define more known according following passage text using than also""".split()
)


def words(s):
    return re.findall(r"[^\W_]+", s.lower())


@lru_cache(24000)
def stem(t):
    if t.endswith("ies") and len(t) > 4:
        return t[:-3] + "y"
    if len(t) > 4 and t.endswith("s") and not t.endswith(("ss", "us", "is")):
        t = t[:-1]
    for end in ("ing", "ed", "e"):
        if len(t) > len(end) + 3 and t.endswith(end):
            return t[: -len(end)]
    return t


def content(s):
    return [stem(t) for t in words(s) if t not in STOP]


def sentences(text):
    text = re.sub(r"[ \t]+", " ", text[:80000])
    text = re.sub(
        r"\b(Mr|Dr|Prof|St|Mrs|Ms|Jr|Sr|vs|e\.g|i\.e)\.",
        lambda m: m[0].replace(".", "\x01"),
        text,
    )
    text = re.sub(r"\b[A-Z]\.(?:[A-Z]\.)*", lambda m: m[0].replace(".", "\x01"), text)
    return [
        x.replace("\x01", ".").strip()
        for x in re.split(r'\n+|(?<=[.!?]) +(?=[A-Z0-9“"\x27])', text)
        if 6 <= len(x.strip()) <= 700
    ][:340]


def rows(q, ss):
    kw = content(q)
    ks = set(kw)
    seq = [content(s) for s in ss]
    df = Counter(t for toks in seq for t in set(toks))
    bigrams = set(zip(kw, kw[1:]))
    prior = set()
    for i, (s, toks) in enumerate(zip(ss, seq)):
        bag = set(toks)
        common = ks & bag
        pair = len(bigrams.intersection(zip(toks, toks[1:])))
        cov = len(common) / max(1, len(ks))
        pos = [j for j, k in enumerate(toks) if k in ks]
        flags = []
        for pat in [
            r"\b(is|are|means|called|known|refers|defined)\b",
            r"\b(because|causes?|therefore|since|due to|so that|results? in)\b",
            r"\b(it|this|they|these|those|such)\b",
        ]:
            flags.append(int(bool(re.search(pat, s.lower()))))
        yield [
            cov,
            len(common),
            sum(t in ks for t in toks) / max(1, len(toks)),
            pair,
            pair / max(1, len(bigrams)),
            len(toks),
            len(bag - ks),
            len(ks),
            i == 0,
            i == len(ss) - 1,
            i / len(ss),
            sum(1 / df[t] for t in common),
            sum(t in common for t in kw[-2:]),
            len(ks & prior),
            len(ks & (bag | prior)),
            int(bool(pos) and pos[0] == 0),
            len(pos) / (1 + pos[-1] - pos[0]) if pos else 0,
            int(s.endswith("?")),
            int(bool(re.search(r"\d", s))),
            int("not" in words(s)),
            *flags,
        ]
        prior = bag


@lru_cache(1)
def model():
    return json.loads(Path(__file__).with_name("reader.json").read_text())


def rank(q, ss, learned=True):
    out = []
    for i, row in enumerate(rows(q, ss)):
        if learned:
            val = 0
            for node in model():
                while isinstance(node, list):
                    f, t, left, right = node
                    node = left if row[f] <= t else right
                val += node
        else:
            val = row[0]
        out.append((val, -i))
    return [-i for val, i in sorted(out, reverse=True)]


def summarize(text, n=2, focus=""):
    ss = sentences(text)
    if not ss:
        return None
    if len(ss) <= n:
        return " ".join(ss)
    bags = [set(content(s)) for s in ss]
    counts = Counter(t for b in bags for t in b)
    target = set(content(focus))

    def score(i, used):
        b = bags[i]
        central = sum(math.log(counts[t]) for t in b) / math.sqrt(1 + len(b))
        return (
            central
            + 3 * len(target & b)
            + 1.3 / (1 + i)
            - 4 * len(b & used) / max(1, len(b))
            - int(ss[i].endswith("?"))
        )

    used = set()
    selected = []
    for _ in range(n):
        i = max(
            (j for j in range(len(ss)) if j not in selected),
            key=lambda j: score(j, used),
        )
        selected.append(i)
        used.update(bags[i])
    return " ".join(ss[i] for i in sorted(selected))
