"""Select the representation by leaving each support image out in turn."""

import numpy as np
from jepa_patch import normalize, predict


def views(rgb, latent):
    # Coarse and fine spatial grids, plus the first spatial moments of color contrasts.
    def pool(d):
        return (
            rgb.reshape(len(rgb), 3, d, 112 // d, d, 112 // d)
            .mean((3, 5))
            .reshape(len(rgb), -1)
        )

    colors = np.concatenate(
        [rgb, 1 - rgb, np.maximum(0, rgb - rgb.mean(1, keepdims=True))], axis=1
    )
    axis = np.linspace(-1, 1, 112, dtype="f")
    mass = colors.sum((2, 3))
    mx = (colors.sum(2) @ axis) / (mass + 1.0e-6)
    my = (colors.sum(3) @ axis) / (mass + 1.0e-6)
    reps = {
        "RGB": pool(14),
        "coarse": pool(4),
        "moments": np.hstack([mx, my, mass / (112 * 112)]),
    }
    if latent is not None:
        reps["JEPA"] = latent
    return reps


def classify_views(reps, labels):
    n = len(labels)
    targets = np.argmax(labels, axis=1)
    choices = {}
    for name, f in reps.items():
        x = normalize(f - f[:n].mean(axis=0))
        gram = x @ x.T
        inv = np.linalg.inv(gram[:n, :n] + 0.15 * np.eye(n))
        loo = labels - (inv @ labels) / np.diag(inv)[:, None]
        quality = (
            int((loo.argmax(1) == targets).sum()),
            -float(np.mean((loo - labels) ** 2)),
        )
        choices[name] = (quality, predict(gram, n, labels))
    winner = max(choices, key=lambda k: choices[k][0])
    return winner, {k: v[1] for k, v in choices.items()}
