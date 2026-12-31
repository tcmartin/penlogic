"""Check that Qwen4 and Qwen3.5 share a vocabulary, and build the shared Qwen/Glimmer token subset."""
from common import *
qv = qwen_vocab(); q4 = vocab(QWEN4); q08 = vocab(Q08)
same4 = sum(a == b for a, b in zip(qv, q4)); same08 = sum(a == b for a, b in zip(qv, q08))
print("qwen3.5 tokenizer.json vs Qwen4 gguf:", same4, "/", len(q4), "| vs 0.8B gguf:", same08, "/", len(q08))
gv = vocab(GLIM); print("glimmer vocab", len(gv), gv[:5], gv[1000:1005])
q, g, s = shared_subset(12000)
print("shared subset", len(q), s[:30], s[-10:])
f = train_freq(); print("coverage of train tokens by subset:", f[q].sum() / f.sum())
