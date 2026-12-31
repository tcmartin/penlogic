"""Cut a training slice from an enwiki shard at an article boundary, tokenize it with the Qwen3.5
tokenizer, and write the vocabulary as raw bytes (for the Rust table builders).

  prep_text.py <shard.txt> <max_bytes> <out_prefix>

Writes <out_prefix>.txt (the exact bytes the tokens decode to), <out_prefix>.u32 (tokens) and
vocab_bytes.bin (u32 count, then per token u16 length + bytes)."""
import sys, json, struct, numpy as np
from tokenizers import Tokenizer
TOK = "/srv/ai/models/Qwen3.5-0.8B/tokenizer.json"
tok = Tokenizer.from_file(TOK)
src, maxb, out = sys.argv[1], int(float(sys.argv[2])), sys.argv[3]

# GPT-2 byte-level mapping: unicode char -> byte
bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
cs = bs[:]
n = 0
for b in range(256):
    if b not in bs:
        bs.append(b); cs.append(256 + n); n += 1
u2b = {chr(c): b for b, c in zip(bs, cs)}
V = tok.get_vocab_size(with_added_tokens=True)
vb = [b""] * V
for s, i in tok.get_vocab(with_added_tokens=True).items():
    try:
        vb[i] = bytes(u2b[ch] for ch in s)
    except KeyError:            # special tokens: never in our text
        vb[i] = b""
with open(out.rsplit("/", 1)[0] + "/vocab_bytes.bin", "wb") as f:
    f.write(struct.pack("<I", V))
    for x in vb:
        f.write(struct.pack("<H", len(x))); f.write(x)

raw = open(src, "rb").read(maxb + 200000)
cut = raw.rfind(b"\n = ", 0, maxb)          # end before the article that crosses max_bytes
raw = raw[:cut + 1]
docs = raw.split(b"\n = ")
docs = [docs[0]] + [b" = " + d for d in docs[1:]]
docs = [d + b"\n" if i < len(docs) - 1 else d for i, d in enumerate(docs)]
assert b"".join(docs) == raw
ids = []
for i in range(0, len(docs), 256):
    for e in tok.encode_batch([d.decode("utf8") for d in docs[i:i + 256]], add_special_tokens=False):
        ids.extend(e.ids)
arr = np.array(ids, dtype=np.uint32)
text = b"".join(vb[t] for t in arr)
print("source bytes", len(raw), "token bytes", len(text), "identical", text == raw, "tokens", len(arr), flush=True)
arr.tofile(out + ".u32")
open(out + ".txt", "wb").write(text)
