"""Check Glimmer's grouped Q/K directions for a same-token retrieval signal."""

import sys, time, json
from pathlib import Path
import numpy as np
import gguf
from tensor_shelf import Shelf
from weight_space import ROOT


def project(shelf, layer, kind, heads, dims):
    name = f"blk.{layer}.attn_{kind}.weight"
    _, _, _, shape, fmt = shelf.tensors[name]
    assert shape == [6656, 4096 if kind == "q" else 256]
    raw = b"".join(shelf.read(name, 128 * h + d) for h in heads for d in dims)
    x = gguf.dequantize(
        np.frombuffer(raw, dtype="u1").reshape(len(heads) * len(dims), -1),
        gguf.GGMLQuantizationType(fmt),
    )
    norm = np.frombuffer(
        shelf.read(f"blk.{layer}.attn_{kind}_norm.weight", 0), dtype="<f4"
    )
    return x.reshape(len(heads), len(dims), 6656), norm[dims]


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def main(index, dest):
    dest.mkdir()
    rng = np.random.default_rng(31908)
    start = time.monotonic()
    scores = []
    with Shelf(index) as s:
        for layer in range(52):
            dims = np.sort(rng.choice(128, 12, replace=False)).tolist()
            q, qn = project(s, layer, "q", range(32), dims)
            k, kn = project(s, layer, "k", range(2), dims)
            align = (unit(q) * np.repeat(unit(k), 16, axis=0)).sum(-1)
            weight = qn * kn
            scores.extend(
                (float(v), layer, h)
                for h, v in enumerate(align @ weight / (np.abs(weight).sum() + 1e-9))
            )
            if layer % 13 == 12:
                print(
                    "scanned",
                    layer + 1,
                    "elapsed",
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
        scores.sort(reverse=True)
        print(
            "top", scores[:5], "median", scores[832], "bottom", scores[-1], flush=True
        )
        (dest / "screen.json").write_text(json.dumps(scores))
        ids = rng.choice(
            len(json.loads((ROOT / "terms.json").read_text())), 1024, replace=False
        )
        x = unit(
            np.memmap(ROOT / "wide/0", dtype="i1", mode="r")
            .reshape(-1, 6656)[ids]
            .astype("f")
        )
        for label, heads in [
            ("high", scores[:6]),
            ("middle", scores[829:835]),
            ("low", scores[-6:]),
        ]:
            logits = []
            for _, l, h in heads:
                q, a = project(s, l, "q", [h], list(range(128)))
                k, b = project(s, l, "k", [h // 16], list(range(128)))
                u = (unit(x @ q[0].T) * a).reshape(32, 32, 128)
                v = (unit(x @ k[0].T) * b).reshape(32, 32, 128)
                logits.append(u @ v.transpose(0, 2, 1))
            z = np.stack(logits).mean(0)
            print(
                label,
                "same",
                int((z.argmax(-1) == np.arange(32)).sum()),
                "swapped keys",
                int((np.roll(z, 1, 2).argmax(-1) == np.arange(32)).sum()),
                "of 1024",
                flush=True,
            )
    print("complete", round(time.monotonic() - start, 2))


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
