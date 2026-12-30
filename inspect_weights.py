"""Offline CPU analysis. Emit only discrete word classes, never vectors."""

import json, struct, re
from pathlib import Path
import numpy as np

root = next(
    Path("~/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots")
    .expanduser()
    .glob("*/config.json")
).parent
file = next(root.glob("*.safetensors"))
with file.open("rb") as f:
    size = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(size))


def tensor(key):
    info = header["model.language_model." + key]
    assert info["dtype"] == "BF16"
    return np.memmap(
        file,
        mode="r",
        dtype="<u2",
        offset=8 + size + info["data_offsets"][0],
        shape=tuple(info["shape"]),
    )


def decode(a):
    return (a.astype("<u4") << 16).view("<f4")


print(root.name, file.resolve().name)
for layer in range(24):
    prefix = f"layers.{layer}."
    if "model.language_model." + prefix + "linear_attn.conv1d.weight" in header:
        w = decode(tensor(prefix + "linear_attn.conv1d.weight"))
        energy = (w * w).sum(axis=(0, 1))
        print(layer, "tap energy fractions", (energy / energy.sum()).round(3))
    else:
        w = decode(tensor(prefix + "self_attn.k_proj.weight"))
        print(layer, "key projection RMS", round(float(np.mean(w * w) ** 0.5), 5))

from seeds import seeds

vocab = json.loads((root / "tokenizer.json").read_text())["model"]["vocab"]
emb = tensor("embed_tokens.weight")


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def vectors(words):
    return unit(decode(emb[[vocab["Ġ" + s] for s in words]]))


groups = [[s for s in g.split() if "Ġ" + s in vocab] for g in seeds]
centers = unit(np.array([vectors(g).mean(0) for g in groups]))
probe = "pretty gigantic ancient cylindrical crimson Australian woolen fishing".split()
words = [s[1:] for s in vocab if re.fullmatch("Ġ[A-Za-z]{3,}", s)]
classes = {}
for i in range(0, len(words), 512):
    batch = words[i : i + 512]
    sim = vectors(batch) @ centers.T
    for s, row in zip(batch, sim):
        k = int(row.argmax())
        if s in probe:
            print(s, k, row.round(2))
        if row[k] > 0.29 and row[k] - sorted(row)[-2] > 0.035:
            classes[s] = k
print("words", len(words), "classified", len(classes))
Path("lexicon.json").write_text(json.dumps(classes, sort_keys=True, indent=1))
