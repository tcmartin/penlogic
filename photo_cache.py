"""Rebuild the feature arrays used by fit_photo.py from Imagenette 320."""

from pathlib import Path
import sys
import numpy as np
from photo_features import describe


def cache(root, output):
    classes = sorted(p.name for p in (root / "train").iterdir() if p.is_dir())
    assert len(classes) == 10
    arrays = {}
    for split, key, count in [("train", "tr", 9469), ("val", "va", 3925)]:
        files = [
            (file, i)
            for i, name in enumerate(classes)
            for file in sorted((root / split / name).glob("*.JPEG"))
        ]
        assert len(files) == count
        arrays["X" + key] = np.stack([describe(file) for file, _ in files])
        arrays["y" + key] = np.array([i for _, i in files])
    np.savez_compressed(output, **arrays)


if __name__ == "__main__":
    cache(Path(sys.argv[1]), sys.argv[2])
