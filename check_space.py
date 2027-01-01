"""Check the standard-library chat scorer against the vectorized experiment."""

import sys, numpy as np
from weight_space import ROOT, selector
from fit_space import data

rows = [row for row in data(sys.argv[1]) if row[3] == 0]
expected = np.load(ROOT / "audit.npy")
s = selector()
assert len(rows) == len(expected) == 2082
errors = []
for i in range(0, len(rows), 23):
    q, choices, _, _ = rows[i]
    scores = s.scores(" ".join(q), [" ".join(a) for a in choices])
    errors.append(max(abs(expected[i] - scores)))
    assert np.argmax(scores) == np.argmax(expected[i])
print("predictions checked", len(errors), "max error", max(errors))
assert max(errors) < 1e-5
