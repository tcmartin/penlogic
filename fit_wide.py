"""Fit noun categories with full-coordinate vocabulary tables. Probe transfer to new verbs."""

import sys, json, zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
from relation_data import partition
from relation_fit import cases, hard_cases, indices, metric, score
from weight_space import ROOT, Space, WIDTHS, split


def verbs(path, s, exclude):
    nodes = defaultdict(list)
    pairs = set()
    with zipfile.ZipFile(path) as db:
        for line in db.open("wordnet/index.verb"):
            if line.startswith(b" "):
                continue
            f = line.split()
            word = f[0].decode()
            if word in s.index and split(word) and s.index[word] not in exclude:
                nodes[f[6 + int(f[3])]].append(s.index[word])
        for line in db.open("wordnet/data.verb"):
            if line.startswith(b" "):
                continue
            f = line.split(b"|")[0].split()
            if f[0] not in nodes:
                continue
            start = 5 + 2 * int(f[3], 16)
            for i in range(start, start + 4 * int(f[start - 1]), 4):
                if f[i] == b"@":
                    for a in nodes[f[0]]:
                        for b in nodes.get(f[i + 1], []):
                            if a != b:
                                pairs.add((a, b))
    return sorted(pairs)


def layout(path, s):
    train, dev, held = partition(path, s)
    fit = indices(train["kind"] + dev["kind"], s)
    test = indices(held["kind"], s)
    seen = {w for pair in fit for w in pair}
    novel = verbs(path, s, seen)
    assert all(not seen.intersection(pair) for pair in test + novel)
    blocks = [
        cases(fit, 239),
        cases(test, 631),
        hard_cases(test, s),
        cases(novel, 734),
        hard_cases(novel, s),
    ]
    return blocks


def features(rows, s, perm=None):
    left = np.repeat(rows[:, 0], 5)
    right = rows[:, 1:].ravel()
    if perm is not None:
        left, right = perm[left], perm[right]
    result = []
    for j, w in enumerate([*WIDTHS, 6656, 6656]):
        if j < 5:
            m = np.frombuffer(s.maps[j], dtype="i1").reshape(-1, w)
        else:
            m = np.memmap(
                ROOT / "wide" / str(j - 5),
                dtype="i1",
                mode="r",
                shape=(len(s.index), w),
            )
        z = []
        for i in range(0, len(left), 128):
            x = m[left[i : i + 128]].astype("f")
            y = m[right[i : i + 128]].astype("f")
            z.extend(
                np.einsum("ij,ij->i", x, y)
                / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))
            )
        result.append(z)
    return np.stack(result, axis=1).reshape(len(rows), 5, -1)


def main(path):
    s = Space(ROOT)
    sets = layout(path, s)
    print("fit, noun, hard noun, verb, hard verb", list(map(len, sets)), flush=True)
    for scrambled in [False, True]:
        perm = (
            np.random.default_rng(386).permutation(len(s.index)) if scrambled else None
        )
        f = features(np.vstack(sets), s, perm)
        x, *tests = np.split(f, np.cumsum(list(map(len, sets)))[:-1])
        for name, cols in [
            ("prior", list(range(5))),
            ("wide", [5, 6]),
            ("combined", list(range(7))),
        ]:
            w = metric(x[:, :, cols], 14)
            outcomes = [score(t[:, :, cols], w) for t in tests]
            print(
                "shuffled" if scrambled else "aligned",
                name,
                [int(a.sum()) for a in outcomes],
                flush=True,
            )
            if name == "prior":
                base = outcomes
            if name == "combined":
                print(
                    "wins losses",
                    [
                        (int((b & ~a).sum()), int((a & ~b).sum()))
                        for a, b in zip(base, outcomes)
                    ],
                    flush=True,
                )
                if not scrambled:
                    assert np.isfinite(w).all()
                    (ROOT / "wide" / "metric.json").write_text(json.dumps(w.tolist()))


if __name__ == "__main__":
    main(sys.argv[1])
