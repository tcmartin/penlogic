"""Optional CPU-only JEPA visual encoder. The classifier remains kernel ridge regression."""

from pathlib import Path
from functools import lru_cache
import sys, os
import numpy as np

FILE = Path(__file__).resolve().parent.parent / "jepa-sensor-v1.npz"


def pack(path, dest):
    from safetensors import safe_open

    rows = {}
    with safe_open(str(path), framework="np") as f:
        for key in f.keys():
            if not key.startswith("encoder.") and key not in ("img_mean", "img_std"):
                continue
            x = f.get_tensor(key).astype("f")
            if x.ndim >= 2 and key.endswith(".weight"):
                scale = (
                    np.maximum(
                        1.0e-12,
                        np.max(np.abs(x), axis=tuple(range(1, x.ndim)), keepdims=True),
                    )
                    / 127
                )
                rows[key] = np.clip(np.rint(x / scale), -127, 127).astype("i1")
                rows[key + ".step"] = scale
            else:
                rows[key] = x
    with open(dest, "xb") as f:
        np.savez_compressed(f, **rows)
    print(
        "checkpoint bytes",
        Path(path).stat().st_size,
        "sensor bytes",
        Path(dest).stat().st_size,
        flush=True,
    )


@lru_cache(1)
def weights():
    import torch

    result = {}
    with np.load(os.environ.get("PENLOGIC_JEPA", FILE), allow_pickle=False) as archive:
        for k in archive.files:
            if k.endswith(".step"):
                continue
            x = archive[k]
            if x.dtype == np.int8:
                x = x.astype("f") * archive[k + ".step"]
            result[k] = torch.from_numpy(x)
    return result


def encode(images):
    import torch
    import torch.nn.functional as F

    w = weights()
    with torch.inference_mode():
        x = torch.as_tensor(images, dtype=torch.float32, device="cpu")
        if x.shape[1:] != (3, 112, 112):
            raise ValueError("Expected RGB frames at 112 pixels")
        x = (x - w["img_mean"]) / w["img_std"]
        x = (
            F.conv2d(x, w["encoder.embed.weight"], w["encoder.embed.bias"], stride=14)
            .flatten(2)
            .transpose(1, 2)
        )
        pos = w["encoder.pos"][:, 1:].reshape(1, 16, 16, 192).permute(0, 3, 1, 2)
        pos = (
            F.interpolate(pos, (8, 8), mode="bicubic", align_corners=False)
            .flatten(2)
            .transpose(1, 2)
        )
        x = torch.cat(
            (
                (w["encoder.cls"] + w["encoder.pos"][:, :1]).expand(len(x), -1, -1),
                x + pos,
            ),
            dim=1,
        )

        def apply(fn, k, v, *args):
            return fn(v, *args, w[k + ".weight"], w[k + ".bias"])

        for i in range(12):
            b = "encoder.blocks." + str(i) + "."
            y = apply(F.layer_norm, b + "n1", x, (192,))
            q, k, v = (
                apply(F.linear, b + "qkv", y)
                .reshape(len(x), 65, 3, 3, 64)
                .permute(2, 0, 3, 1, 4)
            )
            mix = (
                F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(x.shape)
            )
            x = x + apply(F.linear, b + "proj", mix)
            y = apply(F.layer_norm, b + "n2", x, (192,))
            x = x + apply(F.linear, b + "fc2", F.gelu(apply(F.linear, b + "fc1", y)))
        return apply(F.layer_norm, "encoder.norm", x[:, 0], (192,)).numpy()


if __name__ == "__main__":
    pack(sys.argv[1], FILE)
