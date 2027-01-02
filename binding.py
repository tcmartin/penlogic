"""Optional signed Q/K association score. No GGUF files, neural layers or inference server."""

import hashlib, json, os, struct
from functools import lru_cache
from pathlib import Path
from weight_space import dot


@lru_cache(2)
def table(folder, model):
    data = (folder / "binding.bin").read_bytes()
    w = json.loads((folder / "binding.json").read_text())
    if (
        len(w) != 19
        or len(data) != 32 + len(model.index) * 192
        or data[:32] != hashlib.sha256("\n".join(model.index).encode()).digest()
    ):
        raise ValueError
    return data, w


def predict(pairs, query):
    from meta_icl import word_model

    model = word_model(
        os.getenv(
            "PENLOGIC_FOLD",
            str(Path(__file__).resolve().parent.parent / "fold-v2/chat.plc"),
        )
    )
    root = Path(
        os.getenv(
            "PENLOGIC_SKILLS", Path(__file__).resolve().parent.parent / "learner-v1"
        )
    )
    data, w = table(root, model)

    def codes(term):
        if not isinstance(term, str) or term.lower() not in model.index:
            raise ValueError
        i = model.index[term.lower()]
        offset = 32 + 192 * i
        return model.vector(i), [
            int.from_bytes(data[p : p + 16], "little")
            for p in range(offset, offset + 192, 16)
        ]

    def sim(x, y):
        return 1 - bin(x ^ y).count("1") / 64

    a, u = codes(query)
    votes = {}
    for example, label in pairs:
        if example == query:
            return label
        b, v = codes(example)
        f = [dot(a, b)]
        for i in range(0, 12, 2):
            f.extend([sim(u[i], v[i + 1]), sim(u[i], v[i]), sim(u[i + 1], v[i + 1])])
        votes.setdefault(label, []).append(dot(f, w))
    ranks = sorted((sum(items) / len(items), label) for label, items in votes.items())
    if ranks[-1][0] > ranks[-2][0]:
        return ranks[-1][1]
