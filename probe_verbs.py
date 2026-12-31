"""Read selected GGUF input embedding rows and export word similarities only."""

import json, sys
from pathlib import Path
import gguf
import numpy as np


def probe(p, words):
    reader = gguf.GGUFReader(p)
    t = next(t for t in reader.tensors if t.name == "token_embd.weight")
    tokens = reader.fields["tokenizer.ggml.tokens"]
    wanted = {prefix + w: w for w in words for prefix in ("Ġ", "▁")}
    indices = {}
    for i, key in enumerate(tokens.data):
        token = tokens.parts[key].tobytes().decode("utf8", errors="ignore")
        if token in wanted:
            indices[wanted[token]] = i
    print(p.name, t.tensor_type, t.data.shape, len(indices), flush=True)
    print("missing", sorted(set(words) - set(indices)), flush=True)
    rows = gguf.dequantize(t.data[list(indices.values())], t.tensor_type).astype(
        "float32"
    )
    rows /= np.linalg.norm(rows, axis=1, keepdims=True)
    sims = rows @ rows.T
    return {
        w: {u: round(float(s), 5) for u, s in zip(indices, row) if u != w}
        for w, row in zip(indices, sims)
    }


if __name__ == "__main__":
    words = set(Path("vocabulary.txt").read_text().split())
    for path in sys.argv[1:]:
        p = Path(path)
        result = probe(p, words)
        for w in ("pointed", "walked", "gave", "carried", "dropped", "took"):
            if w in result:
                print(w, sorted(result[w].items(), key=lambda z: -z[1])[:6], flush=True)
        Path("../" + p.name.split("-")[0] + ".json").write_text(json.dumps(result))
