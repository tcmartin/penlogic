"""Compare the standard library predictor to the vectorized evaluation and ablate internal weights."""

import sys
import numpy as np
from episode_fit import episodes, groups, trials
from weight_space import ROOT, Space, WIDTHS, predict_labels

s = Space(ROOT)
g = groups(sys.argv[1], s)
terms = list(s.index)
cases = list(episodes(g[1::2], 400, 782))
mats = []
for j, w in enumerate(WIDTHS):
    mat = np.frombuffer(s.maps[j], dtype="i1").reshape(-1, w).astype("f")
    mat /= np.maximum(1.0e-8, np.linalg.norm(mat, axis=1, keepdims=True))
    mats.append(mat)


def combined(weights):
    return np.hstack([m * np.sqrt(w) for w, m in zip(weights, mats) if w])


def count(mat):
    return int(
        (
            np.stack(list(trials(mat, cases))).argmax(axis=2) == np.arange(5).repeat(3)
        ).sum()
    )


train = list(episodes(g[::2], 250, 317))
x = np.stack([np.stack(list(trials(mats[j], train))) for j in (0, 4)], axis=-1)
x = (x - x.mean(2, keepdims=True)).reshape(-1, 2)
y = np.tile(np.eye(5).repeat(3, axis=0) - 0.2, (len(train), 1)).ravel()
w = np.maximum(0, np.linalg.solve(x.T @ x + np.eye(2), x.T @ y))
w *= 2 / w.sum()
print(
    "refit without key tensors", w, count(combined([w[0], 0, 0, 0, w[1]])), flush=True
)
selected = cases[::100]
checked = 0
for (a, b), scores in zip(selected, trials(combined(s.kernel), selected)):
    examples = [(terms[j], str(i // 2)) for i, j in enumerate(a)]
    for idx, row in zip(b, scores):
        assert predict_labels(s, examples, terms[idx]) == str(row.argmax())
        checked += 1
print("chat predictions matched", checked, flush=True)
