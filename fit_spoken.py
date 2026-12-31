import numpy as np, sys
from pathlib import Path
from senses import audio_features


def fit(x, y):
    mean = x.mean(0)
    sd = x.std(0) + 0.0001
    z = (x - mean) / sd
    w = np.linalg.solve(z.T @ z + 100 * np.eye(z.shape[1]), z.T @ np.eye(10)[y])
    return dict(mean=mean, sd=sd, w=w.astype("f"))


def scores(x, m):
    return ((x - m["mean"]) / m["sd"]) @ m["w"]


if __name__ == "__main__":
    files = sorted(Path(sys.argv[1]).glob("*.wav"))
    assert len(files) == 3000
    y, person, index = map(np.array, zip(*(p.stem.split("_") for p in files)))
    y = y.astype(int)
    train = index.astype(int) >= 5
    x = np.stack([audio_features(f.read_bytes()) for f in files])
    assert np.isfinite(x).all()
    margins = []
    for name in sorted(set(person)):
        tr = train & (person != name)
        va = train & (person == name)
        s = scores(x[va], fit(x[tr], y[tr]))
        margins.extend(np.sort(s)[:, -1] - np.sort(s)[:, -2])
        print(name, (s.argmax(1) == y[va]).sum(), len(s), flush=True)
    m = fit(x[train], y[train])
    threshold = np.quantile(margins, 0.45)
    np.savez_compressed("spoken.npz", **m, cutoff=threshold)
    s = scores(x[~train], m)
    confident = np.sort(s)[:, -1] - np.sort(s)[:, -2] >= threshold
    hits = s.argmax(1) == y[~train]
    print(
        "Official test",
        hits.sum(),
        len(hits),
        "accepted",
        confident.sum(),
        "correct among accepted",
        hits[confident].sum(),
    )
