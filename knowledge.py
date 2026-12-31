"""Multiple choice ranking from unrelated science practice and sparse retrieval."""

import random, re, sys, json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import HistGradientBoostingClassifier


def words(x):
    return re.findall(r"[a-z0-9]+", x.lower())


def practice(root):
    for name in ("medmcqa", "sciq", "openbookqa"):
        for batch in pq.ParquetFile(root / (name + ".parquet")).iter_batches(4096):
            for r in batch.to_pylist():
                if name == "medmcqa":
                    if r["choice_type"] != "single":
                        continue
                    q = r["question"]
                    opts = [r["op" + k] for k in "abcd"]
                    y = r["cop"]
                elif name == "sciq":
                    q = r["question"]
                    opts = [r["correct_answer"]] + [
                        r["distractor" + str(i)] for i in range(1, 4)
                    ]
                    y = 0
                else:
                    q = r["question_stem"]
                    opts = r["choices"]["text"]
                    y = r["choices"]["label"].index(r["answerKey"])
                if q and len(opts) == 4 and all(opts) and 0 <= y < 4:
                    yield q, opts, y


def clean(root, questions):
    # Only the isolation stage sees evaluation stems. No answer labels or options.
    blocked = set()
    for q in questions:
        w = words(q)
        blocked.add(tuple(w))
        blocked.update(tuple(w[i : i + 9]) for i in range(len(w) - 8))
    seen = set()
    with (root / "practice.jsonl").open("w") as out:
        for q, opts, y in practice(root):
            w = words(q)
            k = tuple(w)
            if (
                k in seen
                or k in blocked
                or any(tuple(w[i : i + 9]) in blocked for i in range(len(w) - 8))
            ):
                continue
            seen.add(k)
            print(json.dumps([q, opts, y]), file=out)
    print("external practice rows", len(seen))


def features(batch, vector, docs, answers):
    q = vector.transform([x for x, _ in batch])
    opts = vector.transform([v for _, os in batch for v in os])
    matches = q @ docs
    rows = []
    for i, (prompt, choices) in enumerate(batch):
        start, end = matches.indptr[i : i + 2]
        scores = matches.data[start:end]
        ids = matches.indices[start:end]
        select = (
            np.argpartition(-scores, min(63, len(scores) - 1))[:64]
            if len(scores)
            else []
        )
        ids = ids[select]
        scores = scores[select]
        v = opts[4 * i : 4 * i + 4]
        sim = (v @ v.T).toarray()
        np.fill_diagonal(sim, 0)
        related = (v @ answers[ids].T).toarray()
        overlap = (v @ q[i].T).toarray().ravel()
        ws = [words(c) for c in choices]
        neg = bool(re.search(r"\b(except|not|least|incorrect|false)\b", prompt, re.I))
        raw = []
        for j, c in enumerate(choices):
            w = ws[j]
            s = set(w)
            r = related[j]
            other = [set(a) for k, a in enumerate(ws) if k != j]
            raw.append(
                [
                    len(c),
                    len(w),
                    len(s),
                    len(c) / max(1, len(w)),
                    sum(t.isdigit() for t in w),
                    sum(t.isupper() for t in c),
                    c.count(","),
                    c.count("("),
                    int(c.endswith(".")),
                    len(s & set(words(prompt))),
                    sum(len(s & t) for t in other),
                    len(s - set.union(*other)),
                    int(bool(s & {"all", "both", "above"})),
                    int(bool(s & {"none", "neither"})),
                    int(
                        bool(
                            s
                            & {
                                "only",
                                "never",
                                "always",
                                "must",
                                "every",
                                "completely",
                                "impossible",
                            }
                        )
                    ),
                    int(
                        bool(
                            s
                            & {
                                "may",
                                "can",
                                "usually",
                                "often",
                                "sometimes",
                                "generally",
                                "likely",
                            }
                        )
                    ),
                    sim[j].sum(),
                    sim[j].max(),
                    overlap[j],
                    v.indptr[j + 1] - v.indptr[j],
                    (scores * r).max(initial=0),
                    scores @ r,
                    (scores**4) @ r,
                    r.max(initial=0),
                    (scores * (r > 0.7)).sum(),
                    r.sum(),
                ]
            )
        a = np.array(raw)
        rows.extend(
            np.column_stack(
                [a, a - a.mean(0), a == a.max(0), a == a.min(0), np.full(4, neg)]
            )
        )
    return np.array(rows, dtype="f")


class Ranker:
    def __init__(self, path):
        corpus = [json.loads(line) for line in path.open()]
        random.Random(135).shuffle(corpus)
        self.check = corpus[:1500]
        fit = corpus[1500:11500]
        bank = corpus[11500:]
        self.v = TfidfVectorizer(
            stop_words="english", max_df=0.07, sublinear_tf=True, dtype=np.float32
        )
        self.docs = self.v.fit_transform([q + " " + o[y] for q, o, y in bank]).T.tocsr()
        self.answers = self.v.transform([o[y] for _, o, y in bank])
        self.model = HistGradientBoostingClassifier(
            max_iter=85,
            max_leaf_nodes=12,
            l2_regularization=3,
            random_state=413,
            early_stopping=False,
        )
        self.model.fit(
            self.matrix([(q, o) for q, o, _ in fit]),
            np.array([np.arange(4) == y for _, _, y in fit]).ravel(),
        )

    def matrix(self, qs):
        return np.vstack(
            [
                features(qs[i : i + 96], self.v, self.docs, self.answers)
                for i in range(0, len(qs), 96)
            ]
        )

    def predict(self, qs):
        x = self.matrix(qs)
        scores = self.model.decision_function(x).reshape(-1, 4)
        return scores.argmax(1), x[:, 20].reshape(-1, 4).argmax(1)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if "--clean" in sys.argv:
        clean(
            root,
            pq.read_table(root / "mmlu.parquet", columns=["question"])[
                "question"
            ].to_pylist(),
        )
    else:
        k = Ranker(root / "practice.jsonl")
        rng = random.Random(890)
        qs = []
        ys = []
        for q, o, y in k.check:
            order = rng.sample(range(4), 4)
            qs.append((q, [o[j] for j in order]))
            ys.append(order.index(y))
        print(
            "external dev ranker/retrieval",
            [(r == ys).sum().item() for r in k.predict(qs)],
            len(qs),
        )
