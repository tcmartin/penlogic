"""Cross-check the end-to-end chat path on a sample of five-way verb tasks."""

import json, random, sys
from collections import defaultdict
import numpy as np
import chat
from episode_fit import groups, episodes
from fit_wide import verbs
from wide_labels import gram, predict
from weight_space import ROOT, Space


def user(text):
    return dict(role="user", content=text)


def main(path):
    s = Space(ROOT)
    exclude = {t for group in groups(path, s)[::2] for t in group}
    children = defaultdict(list)
    seen = set()
    for a, b in verbs(path, s, exclude):
        if a not in seen:
            children[b].append(a)
        seen.add(a)
    v = [row for row in children.values() if len(row) >= 5]
    sets = list(episodes(v, 200, 7912))[::10]
    rows = np.array([np.r_[a, b] for a, b in sets])
    w = json.loads((ROOT / "wide" / "label-kernel.json").read_text())
    kernel = sum(c * gram(rows, s, j) for j, c in enumerate(w) if c)
    winners = predict(kernel).argmax(2)
    terms = list(s.index)
    rng = random.Random(91)
    matched = correct = 0
    for i, (a, b) in enumerate(sets):
        labels = rng.sample(["qa", "wo", "ep", "tr", "yz"], 5)
        demonstrations = [
            terms[idx] + " -> " + labels[j // 2] for j, idx in enumerate(a)
        ]
        destinations = rng.sample(range(100, 999), 5)
        links = []
        for j, label in enumerate(labels):
            links.extend(
                [
                    label + " -> zzz" + str(j),
                    "zzz" + str(j) + " -> gate " + str(destinations[j]),
                ]
            )
        rng.shuffle(links)
        rng.shuffle(demonstrations)
        q = i % 15
        msgs = [
            user("Learn labels: " + "; ".join(demonstrations)),
            user("Rules: " + "; ".join(links)),
            user("Route " + terms[b[q]] + " using my labels."),
        ]
        reply = chat.completion(dict(messages=msgs))["choices"][0]["message"]["content"]
        matched += int(
            reply.startswith(
                "My guess is gate " + str(destinations[winners[i, q]]) + "."
            )
        )
        correct += int(
            reply.startswith("My guess is gate " + str(destinations[q // 3]) + ".")
        )
    print("chat agreement", matched, "of", len(sets), "correct", correct, flush=True)
    assert matched == len(sets)


if __name__ == "__main__":
    main(sys.argv[1])
