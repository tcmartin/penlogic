"""Rank candidate meanings by context with a small learned scoring rule."""

import json, re, zlib, struct, hashlib, os
from functools import lru_cache
from pathlib import Path
from reader import stem
from weight_space import split, dot


def features(model, word, context, gloss, rank):
    cues = [w for w in split(context) if stem(w) != stem(word)]
    targets = [w for w in split(gloss) if stem(w) != stem(word)]
    overlap = len(set(map(stem, cues)) & set(map(stem, targets)))
    a, b = model.ids(cues), model.ids(targets)
    if not a or not b:
        return [1 / (1 + rank), overlap, 0.0, 0.0, 0.0]
    v = [model.vector(i) for i in b]
    nearest = [max(dot(model.vector(i), y) for y in v) for i in a]
    return [
        1 / (1 + rank),
        overlap,
        dot(model.pooled(cues), model.pooled(targets)),
        max(nearest),
        sum(nearest) / len(nearest),
    ]


class Lexicon:
    def __init__(self, model, path):
        self.model = model
        data = Path(path).read_bytes()
        size = struct.unpack_from("<I", data)[0]
        meta = json.loads(data[4 : 4 + size])
        if meta["vocab"] != fingerprint(model):
            raise ValueError("wrong vocabulary")
        self.weights = meta["weights"]
        self.offsets = meta["offsets"]
        self.data = data[4 + size :]
        if len(self.offsets) != (len(model.index) + 63) // 64 + 1 or self.offsets[
            -1
        ] != len(self.data):
            raise ValueError("incomplete dictionary")

    @lru_cache(32)
    def block(self, k):
        return json.loads(
            zlib.decompress(self.data[self.offsets[k] : self.offsets[k + 1]])
        )

    def senses(self, word):
        if word not in self.model.index:
            return []
        i = self.model.index[word]
        return self.block(i // 64)[i % 64]

    def answer(self, word, context):
        choices = self.senses(word)
        if not choices:
            return
        if not context:
            return "WordNet — " + " / ".join(choices[:3])
        scores = [
            dot(self.weights, features(self.model, word, context, g, i))
            for i, g in enumerate(choices)
        ]
        return "Likely meaning (WordNet) — " + choices[scores.index(max(scores))]


def fingerprint(model):
    return hashlib.sha256("\n".join(model.index).encode()).hexdigest()


@lru_cache(1)
def lexicon(path):
    from folded_space import Folded

    return Lexicon(Folded(path), Path(path).with_suffix(".senses"))


def handle(messages):
    text = messages[-1].get("content")
    if not isinstance(text, str):
        return
    q = text.strip().rstrip("?")
    m = re.fullmatch(r"(?i)(?:/sense |define )([a-z]+)(?: (?:in )?(.+))?", q)
    if (
        q.lower().startswith("define ")
        and m
        and m[2]
        and not q.lower().startswith("define " + m[1].lower() + " in ")
    ):
        return
    if not m:
        m = re.fullmatch(
            r"(?i)what does (?:the word )?([a-z]+) mean(?: (?:in |when )?(.+))?", q
        )
    if not m:
        return
    word, ctx = m.groups()
    ctx = ctx or ""
    if ctx.lower() == "here":
        ctx = next(
            (
                x["content"]
                for x in reversed(messages[:-1])
                if x.get("role") == "user" and isinstance(x.get("content"), str)
            ),
            "",
        )
    path = os.environ.get(
        "PENLOGIC_FOLD",
        str(Path(__file__).resolve().parent.parent / "fold-v2/chat.plc"),
    )
    try:
        return lexicon(path).answer(word.lower(), ctx[:600])
    except (OSError, ValueError, struct.error, zlib.error):
        return
