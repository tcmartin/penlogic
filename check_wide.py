"""Compare the runtime on randomized two-hop rule chains with the offline scores."""

import json, random, sys
import numpy as np
from fit_wide import layout, features
from weight_space import ROOT
from category_transfer import categories, handle


def main(path):
    model = categories()
    s = model.space
    terms = list(s.index)
    rng = random.Random(404)
    for name, rows in zip(
        ["noun", "hard noun", "verb", "hard verb"], layout(path, s)[1:]
    ):
        chosen = rows[np.linspace(0, len(rows) - 1, 24, dtype=int)]
        scores = features(chosen, s) @ model.weights
        matches = correct = 0
        for row, z in zip(chosen, scores):
            child = terms[row[0]]
            parents = [terms[i] for i in row[1:]]
            destinations = rng.sample(range(100, 999), 5)
            rules = []
            for p, mid, num in zip(
                parents, ["vexra", "zolwe", "jaxra", "tivro", "quixa"], destinations
            ):
                rules.extend([p + " -> " + mid, mid + " -> gate " + str(num)])
            rng.shuffle(rules)
            q = "Rules: " + "; ".join(rules) + ". Question: Route " + child + "."
            reply = handle([dict(role="user", content=q)]) or ""
            matches += int(
                reply.startswith(
                    "My guess is gate " + str(destinations[z.argmax()]) + "."
                )
            )
            correct += int(
                reply.startswith("My guess is gate " + str(destinations[0]) + ".")
            )
        print(
            name, "matched", matches, "of", len(chosen), "correct", correct, flush=True
        )
        if matches != len(chosen):
            raise AssertionError("Runtime disagrees with the fitted model")


if __name__ == "__main__":
    main(sys.argv[1])
