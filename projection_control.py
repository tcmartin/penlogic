"""Control for extra dimensions by breaking alignment with Glimmer's vocabulary axes."""

import sys, json
import numpy as np
from glimmer_file import directory, read
from bake_relations import columns, unit
from relation_fit import metric, score, indices, cases, hard_cases
from relation_data import partition
from weight_space import ROOT, Space, WIDTHS


def main(path, wordnet):
    s = Space(ROOT)
    train, dev, test = partition(wordnet, s)
    fit = indices(train["kind"] + dev["kind"], s)
    check = indices(test["kind"], s)
    rows = np.vstack([cases(fit, 239), cases(check, 631), hard_cases(check, s)])
    ids, inverse = np.unique(rows, return_inverse=True)
    pairs = inverse.reshape(rows.shape)
    left = np.repeat(pairs[:, 0], 5)
    right = pairs[:, 1:].ravel()

    def sim(x):
        out = []
        for i in range(0, len(left), 256):
            out.extend(
                np.einsum("ij,ij->i", x[left[i : i + 256]], x[right[i : i + 256]])
            )
        return np.asarray(out)

    def report(name, features):
        x = np.stack(features, axis=1).reshape(len(rows), 5, -1)
        w = metric(x[: len(fit)], 14)
        h = score(x[len(fit) :], w)
        print(
            name,
            "parent",
            int(h[: len(check)].sum()),
            "hard",
            int(h[len(check) :].sum()),
            flush=True,
        )

    prior = [
        sim(unit(np.frombuffer(m, dtype="i1").reshape(-1, w)[ids].astype("f")))
        for m, w in zip(s.maps, WIDTHS)
    ]
    tok, t = directory(path)
    entry = {w: i for i, w in enumerate(tok)}
    terms = list(s.index)
    idx = [
        entry["Ġ" + terms[i]] if "Ġ" + terms[i] in entry else entry[terms[i]]
        for i in ids
    ]
    print("unique words", len(idx), flush=True)
    original = []
    aligned = []
    controls = [[] for _ in range(3)]
    for side in ["input", "output"]:
        mats = []
        for layer, start in [(12, 4096), (34, 10240), (49, 15360)]:
            for op in (["gate", "up"] if side == "input" else ["down"]):
                info = t[f"blk.{layer}.ffn_{op}.weight"]
                x = (
                    columns(path, info, start)
                    if op == "down"
                    else read(path, info, slice(start, start + 256))
                )
                mats.append(unit(x))
        m = np.vstack(mats)
        x = np.empty((len(idx), m.shape[1]), dtype="f")
        for i in range(0, len(idx), 256):
            x[i : i + 256] = read(
                path,
                t["token_embd.weight" if side == "input" else "output.weight"],
                idx[i : i + 256],
            )
        original.append(sim(unit(x - x.mean(0))))

        def features(mat):
            for y in np.hsplit(x @ mat.T, len(mats)):
                z = np.rint(np.clip(400 * unit(y - y.mean(0)), -127, 127))
                yield sim(unit(z))

        aligned.extend(features(m))
        for i, out in enumerate(controls):
            rng = np.random.default_rng(839 + i)
            perm = rng.permutation(x.shape[1])
            signs = rng.choice([-1, 1], size=x.shape[1]).astype("f")
            out.extend(features(m[:, perm] * signs))
        print("completed", side, flush=True)
        del x
    report("prior", prior)
    report("prior plus full vocabulary rows", prior + original)
    report("prior plus projections", prior + aligned)
    for i, out in enumerate(controls):
        report("prior plus scrambled axes " + str(i), prior + out)


if __name__ == "__main__":
    main(*sys.argv[1:])
