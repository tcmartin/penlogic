"""Tokenize text files with the Qwen3.5 tokenizer (a shared vocabulary, no model weights)."""
import sys, glob, numpy as np
from tokenizers import Tokenizer
snap = glob.glob("/home/trevor/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/*/tokenizer.json")[0]
tok = Tokenizer.from_file(snap)
for path in sys.argv[1:]:
    text = open(path, encoding="utf8").read()
    # Split on article boundaries so batches stay manageable; tokens are joined back in order.
    chunks, buf = [], []
    for line in text.splitlines(keepends=True):
        buf.append(line)
        if len(buf) >= 2000:
            chunks.append("".join(buf)); buf = []
    if buf:
        chunks.append("".join(buf))
    ids = []
    for i in range(0, len(chunks), 64):
        for e in tok.encode_batch(chunks[i:i + 64], add_special_tokens=False):
            ids.extend(e.ids)
    arr = np.array(ids, dtype=np.uint32)
    name = path.split("/")[-1].replace(".txt", "")
    arr.tofile(f"tok/{name}.u32")
    print(name, len(arr), "tokens", len(text.encode()), "bytes", round(len(text.encode()) / len(arr), 3), "bytes/token", flush=True)
