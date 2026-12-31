"""Tokenize the first 400 MB of data/enwiki/shard0.txt with the Qwen3.5 tokenizer (natural punctuation,
fresh December 2026 titles already excluded by extract_wiki.py). Output: cache/enwiki400m.u32"""
import numpy as np, os
from tokenizers import Tokenizer
from common import QTOK, LM
tok = Tokenizer.from_file(QTOK)
f = open(os.path.join(LM, "data/enwiki/shard0.txt"), encoding="utf8")
out = open("cache/enwiki400m.u32", "wb"); total = 0; nb = 0
while nb < 400_000_000:
    lines = f.readlines(4_000_000)
    if not lines: break
    nb += sum(len(l.encode()) for l in lines)
    chunks = ["".join(lines[i:i + 200]) for i in range(0, len(lines), 200)]
    for e in tok.encode_batch(chunks, add_special_tokens=False):
        a = np.array(e.ids, dtype=np.uint32); a.tofile(out); total += len(a)
    print(nb, total, flush=True)
print("done", nb, "bytes", total, "tokens")
