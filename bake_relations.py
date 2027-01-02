"""Project word rows onto matched feed-forward coordinates. No forward pass."""

import json, sys
from pathlib import Path
import numpy as np
import gguf
from glimmer_file import directory, read


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.0e-12)


def columns(path, t, start):
    (width, n), kind, pos = t
    block, size = gguf.GGML_QUANT_SIZES[kind]
    assert start % block == 0 and 256 % block == 0
    view = np.memmap(
        path, dtype="u1", mode="r", offset=pos, shape=(n, width // block * size)
    )
    chunk = view[:, start // block * size : (start + 256) // block * size].copy()
    return gguf.dequantize(chunk, kind).reshape(n, 256).T.copy()


def main(path, root):
    tok, t = directory(path)
    ids = {w: i for i, w in enumerate(tok)}
    terms = json.loads((root / "terms.json").read_text())
    index = np.array([ids["Ġ" + w] if "Ġ" + w in ids else ids[w] for w in terms])
    assert np.all(np.diff(index) > 0)
    dest = root / "relations"
    dest.mkdir(exist_ok=False)
    for side in ("input", "output"):
        projections = []
        for layer, start in [(12, 4096), (34, 10240), (49, 15360)]:
            for op in (["gate", "up"] if side == "input" else ["down"]):
                name = f"blk.{layer}.ffn_{op}.weight"
                info = t[name]
                x = (
                    columns(path, info, start)
                    if op == "down"
                    else read(path, info, slice(start, start + 256))
                )
                print(
                    name,
                    start,
                    info[1].name,
                    x.shape,
                    round(float(x.std()), 6),
                    flush=True,
                )
                projections.append(unit(x))
        m = np.vstack(projections)
        vectors = np.empty((len(index), len(m)), dtype="f")
        for i in range(0, len(index), 256):
            x = read(
                path,
                t["token_embd.weight" if side == "input" else "output.weight"],
                index[i : i + 256],
            )
            vectors[i : i + 256] = x @ m.T
        assert np.isfinite(vectors).all()
        for j, rows in enumerate(np.hsplit(vectors, len(projections))):
            v = unit(rows - rows.mean(0))
            np.rint(np.clip(400 * v, -127, 127)).astype("i1").tofile(
                dest / (side + str(j))
            )
        print("completed", side, len(index), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
