"""Compress the visual patch metric and match examples without running a neural net."""

import hashlib, json, os, struct
from pathlib import Path
import numpy as np

DEFAULT = Path(__file__).resolve().parent.parent / "jepa-patch-v1.npz"


def compile_patch(checkpoint, dest):
    with open(checkpoint, "rb") as f:
        length = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(length))
        info = header["encoder.embed.weight"]
        assert info["dtype"] == "F32" and info["shape"] == [192, 3, 14, 14]
        start, end = info["data_offsets"]
        f.seek(length + 8 + start)
        buf = f.read(end - start)
    print("filter SHA256", hashlib.sha256(buf).hexdigest())
    rgb = np.frombuffer(buf, dtype="<f4").reshape(192, 3, 196)
    # Restrict the filter bank to intensity changes, cancel constant offsets.
    w = (rgb / np.array([0.229, 0.224, 0.225])[None, :, None]).sum(axis=1)
    w -= w.mean(1, keepdims=True)
    _, s, v = np.linalg.svd(w, full_matrices=False)
    basis = v[:32]
    scale = np.max(np.abs(basis), axis=1) / 127
    packed = np.rint(basis / scale[:, None]).astype("i1")
    with open(dest, "xb") as f:
        np.savez_compressed(
            f, rows=packed, scale=scale.astype("f"), singular=s[:32].astype("f")
        )
    print(
        "energy retained",
        float((s[:32] @ s[:32]) / (s @ s)),
        "bytes",
        Path(dest).stat().st_size,
    )


def basis():
    with np.load(os.environ.get("PENLOGIC_PATCH", DEFAULT), allow_pickle=False) as f:
        x = f["rows"] * f["scale"][:, None]
        s = f["singular"]
    if x.shape != (32, 196) or s.shape != (32,) or not np.isfinite(x).all():
        raise ValueError("Bad patch basis")
    return x, s


def normalize(x):
    return x / np.maximum(1e-8, np.linalg.norm(x, axis=-1, keepdims=True))


def patches(images):
    """Standardize contrast and polarity, resize a grayscale thumbnail to a single patch."""
    from PIL import Image

    rows = []
    for img in images:
        x = np.asarray(
            img.convert("L").resize((14, 14), Image.Resampling.BILINEAR), dtype="f"
        )
        border = np.r_[x[0], x[-1], x[:, 0], x[:, -1]]
        if x.mean() < border.mean():
            x = -x
        rows.append((x - x.mean()).ravel())
    return normalize(np.stack(rows))


def dct():
    modes = sorted(
        (a * a + b * b, a, b) for a in range(14) for b in range(14) if a + b
    )[:32]
    c = np.cos(np.outer(np.arange(14), np.pi * (np.arange(14) + 0.5) / 14))
    return normalize(
        np.stack([np.outer(c[a], c[b]).ravel() for _, a, b in modes])
    ).astype("f")


def features(pixels):
    u, s = basis()
    return np.hstack([pixels, normalize(pixels @ dct().T), normalize(pixels @ u.T)])


def predict(k, n, y):
    # k is an optional batch of query+support Gram matrices.
    return k[..., n:, :n] @ np.linalg.solve(
        k[..., :n, :n] + 0.15 * np.eye(n), np.broadcast_to(y, (*k.shape[:-2], *y.shape))
    )


if __name__ == "__main__":
    import sys

    compile_patch(sys.argv[1], DEFAULT)
