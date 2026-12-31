"""Read input-embedding rows of concept words from a local GGUF model (no inference; CPU, memory-mapped)
and write their cosine-similarity matrix. Used only to try a concept-based search order."""
import json, sys
import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

WORDS = ["rotate", "flip", "mirror", "transpose", "crop", "compress", "scale", "tile", "gravity", "fall", "fill",
         "outline", "symmetry", "color", "remove", "keep", "largest", "smallest", "count", "line", "ray", "connect",
         "sort", "shear", "sample", "pad", "panel", "overlay", "border", "inside", "noise", "repeat", "extend",
         "pattern", "move", "copy", "shape", "object", "grid", "half", "corner", "center", "diagonal", "enclosed",
         "hole", "frame", "rectangle", "square", "histogram", "band", "room", "union", "intersection", "difference"]


def main(path, out):
    r = GGUFReader(path)
    toks = None
    for f in r.fields.values():
        if f.name == "tokenizer.ggml.tokens":
            toks = [bytes(f.parts[i]).decode("utf-8", "replace") for i in f.data]
    emb = next(t for t in r.tensors if t.name == "token_embd.weight")
    idx = {t: i for i, t in enumerate(toks)}
    rows = {}
    for w in WORDS:
        for cand in ("Ġ" + w, "▁" + w, w):
            if cand in idx:
                i = idx[cand]
                break
        else:
            continue
        data = emb.data[i:i + 1]
        v = dequantize(np.asarray(data), emb.tensor_type).reshape(-1).astype(np.float32)
        rows[w] = v / (np.linalg.norm(v) + 1e-9)
    names = list(rows)
    M = np.stack([rows[n] for n in names])
    S = M @ M.T
    json.dump({"model": path.split("/")[-1], "words": names, "sim": np.round(S, 4).tolist()}, open(out, "w"))
    for n, row in zip(names, S):
        top = [names[j] for j in np.argsort(-row)[1:5]]
        print(n, "->", ", ".join(top))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
