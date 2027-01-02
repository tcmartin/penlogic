"""Retain all vocabulary coordinates in centered, signed byte rows."""

import hashlib, json, sys
from pathlib import Path
import numpy as np
from glimmer_file import directory, read


def main(path, root):
    tokens, t = directory(path)
    idx = {w: i for i, w in enumerate(tokens)}
    terms = json.loads((root / "terms.json").read_text())
    ids = [idx["Ġ" + w] if "Ġ" + w in idx else idx[w] for w in terms]
    assert ids == sorted(set(ids))
    tmp = root / "wide.building"
    tmp.mkdir()
    for j, name in enumerate(["token_embd.weight", "output.weight"]):
        assert t[name][0][0] == 6656
        # Use temporary disk storage to avoid a second dequantization.
        scratch = tmp / "raw"
        total = np.zeros(6656, dtype="d")
        with scratch.open("wb") as f:
            for i in range(0, len(ids), 256):
                block = read(path, t[name], ids[i : i + 256])
                total += block.sum(0, dtype="d")
                block.tofile(f)
        mean = (total / len(ids)).astype("f")
        with scratch.open("rb") as src, (tmp / str(j)).open("wb") as dst:
            for i in range(0, len(ids), 256):
                x = np.fromfile(src, dtype="f", count=256 * 6656).reshape(-1, 6656)
                x -= mean
                x /= np.linalg.norm(x, axis=1, keepdims=True)
                assert np.isfinite(x).all()
                np.rint(np.clip(x * 1800, -127, 127)).astype("i1").tofile(dst)
        scratch.unlink()
        print(name, len(ids), (tmp / str(j)).stat().st_size, flush=True)
    (tmp / "vocab.sha256").write_text(
        hashlib.sha256((root / "terms.json").read_bytes()).hexdigest()
    )
    tmp.rename(root / "wide")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
