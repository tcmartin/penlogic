"""Sweep all Glimmer attention blocks and compile a small signed metric codebook."""

import json, sys, time
from pathlib import Path
import numpy as np
from glimmer_file import directory, read
from weight_space import ROOT


def norm(x):
    return x / np.maximum(1.0e-10, np.linalg.norm(x, axis=1, keepdims=True))


def pack(x):
    # Quantize to 16 signed levels after centering and normalizing the row.
    x = norm(x - x.mean(0))
    q = np.clip(np.floor(x * (2.7 * np.sqrt(x.shape[1])) + 8), 0, 15).astype("u1")
    return q[:, ::2] | (q[:, 1::2] << 4)


def main(path, dest):
    start = time.monotonic()
    dest.mkdir(exist_ok=False)
    _, tensors = directory(path)
    terms = json.loads((ROOT / "terms.json").read_text())
    (dest / "terms.json").write_text(json.dumps(terms, separators=(",", ":")))
    rng = np.random.default_rng(472)
    blocks = []
    for layer in range(52):
        parts = []
        for kind in ["k", "v"]:
            k = f"blk.{layer}.attn_{kind}.weight"
            info = tensors[k]
            assert info[0] == [6656, 256]
            # Sample both KV heads, from every block.
            sample = np.r_[
                rng.choice(128, 4, replace=False),
                128 + rng.choice(128, 4, replace=False),
            ]
            parts.append(norm(read(path, info, np.sort(sample))))
        blocks.append(np.vstack(parts))
        if layer % 13 == 12:
            print(
                "blocks",
                layer + 1,
                "elapsed",
                round(time.monotonic() - start, 1),
                flush=True,
            )
    axes = np.vstack(blocks)
    np.save(dest / "axes.npy", axes)
    data = [
        np.memmap(
            ROOT / "wide" / str(j), dtype="i1", mode="r", shape=(len(terms), 6656)
        )
        for j in range(2)
    ]

    # Both views map to a common set of axes. Keep the larger output contribution.
    def mixed(indices):
        return norm(
            0.5 * norm(data[0][indices].astype("f"))
            + norm(data[1][indices].astype("f"))
        )

    anchors = mixed(rng.choice(len(terms), 512, replace=False))
    rng2 = np.random.default_rng(432)
    control = axes[:, rng2.permutation(6656)] * rng2.choice([-1, 1], 6656).astype("f")
    for name, m in [("layers", axes), ("landmarks", anchors), ("scrambled", control)]:
        y = np.empty((len(terms), len(m)), dtype="f")
        for i in range(0, len(terms), 384):
            y[i : i + 384] = mixed(slice(i, i + 384)) @ m.T
        assert np.isfinite(y).all()
        np.save(dest / (name + ".npy"), y)
        code = pack(y)
        code.tofile(dest / (name + ".bin"))
        print(
            name,
            y.shape,
            code.nbytes,
            "elapsed",
            round(time.monotonic() - start, 1),
            flush=True,
        )
    print("complete", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
