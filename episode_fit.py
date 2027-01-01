"""Fit a similarity kernel on WordNet sibling groups, then transfer to disjoint groups."""

import sys, hashlib, json, zipfile, random
from collections import defaultdict
from pathlib import Path
import numpy as np
from weight_space import ROOT, WIDTHS, Space, split


def groups(path, space):
    if (
        hashlib.sha256(Path(path).read_bytes()).hexdigest()
        != "cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59"
    ):
        raise ValueError("expected WordNet archive from nltk_data")
    g = defaultdict(list)
    with zipfile.ZipFile(path) as db:
        first = {}
        for line in db.open("wordnet/index.noun"):
            if line.startswith(b" "):
                continue
            fields = line.split()
            term = fields[0].decode("ascii")
            if term in space.index and split(term):
                first[term] = fields[6 + int(fields[3])]
        for line in db.open("wordnet/data.noun"):
            if line.startswith(b" "):
                continue
            f = line.split(b"|")[0].split()
            end = 4 + 2 * int(f[3], 16)
            parent = next(
                (f[i + 1] for i in range(end + 1, len(f), 4) if f[i] == b"@"), None
            )
            if not parent:
                continue
            for item in f[4:end:2]:
                t = item.decode("ascii").lower()
                if first.get(t) == f[0]:
                    g[parent].append(space.index[t])
    out = [sorted(set(v)) for _, v in sorted(g.items()) if len(set(v)) >= 5]
    assert len(set(i for row in out for i in row)) == sum(map(len, out))
    random.Random(98345).shuffle(out)
    return out


def episodes(groups, n, seed):
    rng = random.Random(seed)
    for i in range(n):
        terms = np.array([rng.sample(g, 5) for g in rng.sample(groups, 5)])
        yield terms[:, :2].ravel(), terms[:, 2:].ravel()


def trials(bank, cases):
    y = np.eye(5).repeat(2, axis=0)
    for a, b in cases:
        k = bank[a]
        yield bank[b] @ k.T @ np.linalg.solve(k @ k.T + 0.15 * np.eye(10), y)


def main(path):
    s = Space(ROOT)
    g = groups(path, s)
    train, test = g[::2], g[1::2]
    print(
        "groups and terms",
        [(len(x), sum(map(len, x))) for x in [train, test]],
        flush=True,
    )
    tables = [
        np.frombuffer(m, dtype="i1").reshape(-1, w).astype("f") / 500
        for m, w in zip(s.maps, WIDTHS)
    ]
    for m in tables:
        m /= np.maximum(1.0e-8, np.linalg.norm(m, axis=1, keepdims=True))

    def combine(w):
        return np.hstack(
            [m * np.sqrt(float(v)) for m, v in zip(tables, w) if v > 0]
        ).astype("f")

    def evaluate(m, cases):
        pred = np.stack(list(trials(m, cases))).argmax(axis=2)
        return (pred == np.arange(5).repeat(3)).sum(axis=1)

    # Select nonnegative channel weights by minimizing mean squared class error on training episodes.
    cases = list(episodes(train, 250, 317))
    f = np.stack([np.stack(list(trials(m, cases))) for m in tables], axis=-1)
    x = (f - f.mean(2, keepdims=True)).reshape(-1, 5)
    y = np.tile(np.eye(5).repeat(3, axis=0) - 0.2, (len(cases), 1)).ravel()
    w = np.maximum(0, np.linalg.solve(x.T @ x + np.eye(5), x.T @ y))
    w *= 2 / w.sum()
    print("learned coefficients", w, flush=True)
    (ROOT / "kernel.json").write_text(json.dumps(w.tolist()))
    cases = list(episodes(test, 400, 782))
    bank = combine(w)
    shuffled = bank[np.random.default_rng(233).permutation(len(bank))]
    for name, m in [
        ("permuted", shuffled),
        ("input", tables[0]),
        ("output", tables[4]),
        ("input+output", combine([1, 0, 0, 0, 1])),
        ("learned", bank),
    ]:
        hit = evaluate(m, cases)
        print(
            name,
            int(hit.sum()),
            "of",
            hit.size * 15,
            round(hit.mean() / 15 * 100, 2),
            flush=True,
        )


if __name__ == "__main__":
    main(sys.argv[1])
