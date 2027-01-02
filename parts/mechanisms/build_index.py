"""Parse each GGUF header once and cache tensor offsets; check memmap reads against gguf-py's views."""
import numpy as np
from common import *
from common import _tindex
for P in (Q08, GLIM, QWEN4, DFLASH):
    idx = _tindex(P)
    r, t = reader(P)
    bad = 0
    for n in list(t)[:50]:
        a, _ = raw_tensor(P, n)
        if not np.array_equal(np.asarray(a).ravel()[:1000], np.asarray(t[n].data).ravel()[:1000]): bad += 1
    print(P, len(idx), "tensors, mismatches in first 50:", bad, flush=True)
    for k in ("tokenizer.ggml.tokens",):
        pass
# vocab caches
import json
json.dump(vocab(GLIM), open("cache/vocab_glimmer.json", "w"))
print("done")
