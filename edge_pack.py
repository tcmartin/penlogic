"""Store ordered neighbor IDs. No test questions or labels enter this file."""

import hashlib, json, struct, sys
from pathlib import Path
import numpy as np


def collect(folder):
    parts = sorted(folder.glob("*.npz"), key=lambda p: int(p.stem))
    return np.vstack([np.load(p)["ids"] for p in parts])


def build(folder, dest, k):
    names = json.loads((folder / "terms.json").read_text())
    data = collect(folder)
    assert data.shape == (len(names), 64) and 1 <= k <= 64
    digest = hashlib.sha256("\n".join(names).encode()).digest()
    with dest.open("xb") as f:
        f.write(struct.pack("<4sI32s", b"PLN1", k, digest))
        data[:, :k].astype("<u2").tofile(f)
    print("packed", k, dest.stat().st_size, flush=True)


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
