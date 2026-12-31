"""Look inside Qwen4-35B-A3B for code knowledge, reading weights only (CPU, no forward pass).

(a) MoE experts. For every layer, score each of the 256 routers by how much
    more they prefer Python tokens than plain English words (direct path:
    router · normalized token embedding). For the most code-preferring
    experts, run the expert MLP (gate/up/down) on each description word's
    embedding, weight it by the router probability, and read the result
    through output.weight onto the first token of each operation's Python
    spelling. Summed over experts this gives a word -> operation table.
(b) Attention heads (the 10 full-attention layers, 16 heads each). Each
    head's OV circuit W_O,h W_V,kv(h) maps a token embedding to an output
    direction. We score heads without using any task labels: how often an
    opening bracket maps to its own closer, and how much of a description
    word's output mass lands on Python tokens rather than English words.
    The top heads give a second word -> operation table.

Approximations, stated plainly: the direct path ignores everything earlier
layers add to the residual stream, the 4-way hyper-connection mixing and
the final norm. Results are a guide to what single components encode.

usage: python deep_qwen4.py   (writes data/deep-*.json and prints a report)
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import embed_gguf  # noqa: E402
import embed_prior  # noqa: E402
import prior  # noqa: E402
import tasks  # noqa: E402

D = "/srv/ai/models/qwen4-35b-a3b/UD-IQ4_XS/"
FILES = [D + "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", D + "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"]
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


import gguf  # noqa: E402

READERS = [gguf.GGUFReader(f) for f in FILES]
TENS = {t.name: t for r in READERS for t in r.tensors}
f = READERS[0].fields["tokenizer.ggml.tokens"]
VOCAB = [bytes(f.parts[i]).decode("utf-8", "replace") for i in f.data]
INDEX = {}
for k, s in enumerate(VOCAB):
    INDEX.setdefault(s, k)
MAXLEN = 64


def deq(name, rows=None):
    t = TENS[name]
    data = np.asarray(t.data if rows is None else t.data[rows])
    if t.tensor_type.name in ("F32",):
        return data.astype(np.float32)
    if t.tensor_type.name == "BF16":
        return (data.astype(np.uint32) << 16).view(np.float32) if data.dtype == np.uint16 else \
            gguf.quants.dequantize(data, t.tensor_type)
    return gguf.quants.dequantize(data, t.tensor_type).astype(np.float32)


def seg(text):
    return embed_gguf.segment(text, INDEX, MAXLEN)


def rmsn(x):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6)


# ---------------------------------------------------------------- token sets
words = set()
for _, text, name, _ in prior.corpus(include_dev=True):
    words |= prior.words(text, name)
for tk in tasks.load("humaneval") + tasks.load("mbpp"):
    words |= prior.words(tk.description, tk.name)
WORDS = sorted(words)
SP = embed_prior.spellings()
OPS = sorted(SP)
PY = ["def", "return", "for", "in", "if", "else", "elif", "lambda", "import", "while", "range", "len",
      "sorted", "sum", "int", "str", "list", "dict", "set", "tuple", "max", "min", "print", "append",
      "split", "join", "True", "False", "None", "not", "and", "or", "enumerate", "zip", "isinstance",
      "self", "count", "index", "upper", "lower", "abs", "round", "map", "filter", "reversed"]
PY_TOK = [i for w in PY for i in seg("Ġ" + w)[:1]] + [INDEX[s] for s in
                                                      ["(", ")", "[", "]", ":", "Ġ=", "Ġ==", "Ġ+", "):", "Ġ%", ",", "{", "}"]
                                                      if s in INDEX]
ENGLISH = ["the", "and", "people", "house", "beautiful", "yesterday", "family", "music", "weather", "story",
           "friend", "happy", "city", "country", "morning", "water", "child", "garden", "letter", "money",
           "school", "doctor", "summer", "dinner", "river", "mountain", "teacher", "window", "flower", "kitchen"]
EN_TOK = [seg("Ġ" + w)[0] for w in ENGLISH]
BRACKETS = [("(", ")"), ("[", "]"), ("{", "}")]
BR_TOK = {s: INDEX[s] for p in BRACKETS for s in p}

word_ids = {w: seg("Ġ" + w) for w in WORDS}
op_first = {o: [seg("Ġ" + s)[0] if seg("Ġ" + s) else None for s in sorted(SP[o])] for o in OPS}
cand_out = sorted({i for v in op_first.values() for i in v if i is not None} | set(PY_TOK) | set(EN_TOK)
                  | set(BR_TOK.values()))
need_emb = sorted({i for v in word_ids.values() for i in v} | set(PY_TOK) | set(EN_TOK) | set(BR_TOK.values()))
log("words", len(WORDS), "ops", len(OPS), "emb rows", len(need_emb), "out rows", len(cand_out))
EMB = dict(zip(need_emb, deq("token_embd.weight", need_emb)))
OUTR = dict(zip(cand_out, deq("output.weight", cand_out)))
X = np.stack([rmsn(np.mean([EMB[i] for i in word_ids[w]], 0)) for w in WORDS])  # words x 2048
XPY = rmsn(np.stack([EMB[i] for i in PY_TOK]))
XEN = rmsn(np.stack([EMB[i] for i in EN_TOK]))
OPV = np.stack([np.mean([OUTR[i] for i in op_first[o] if i is not None], 0) for o in OPS])  # ops x 2048
OPV = OPV - np.mean([OUTR[i] for i in cand_out], 0)
log("token rows loaded")

nlayers = 41
full_attn = [L for L in range(nlayers) if f"blk.{L}.attn_v.weight" in TENS]
log("full-attention layers", full_attn)


def silu(z):
    return z / (1 + np.exp(-z))


# ---------------------------------------------------------------- (a) experts
moe_table = np.zeros((len(WORDS), len(OPS)), np.float64)
expert_notes = []
TOPK = 6
for L in range(nlayers):
    R = deq(f"blk.{L}.ffn_gate_inp.weight")  # 256 x 2048
    if R.shape[0] != 256:
        R = R.T
    pref = (XPY @ R.T).mean(0) - (XEN @ R.T).mean(0)  # code preference per expert
    z = (pref - pref.mean()) / (pref.std() + 1e-8)
    top = np.argsort(-z)[:TOPK]
    logits_w = X @ R.T  # words x 256
    probs = np.exp(logits_w - logits_w.max(1, keepdims=True))
    probs /= probs.sum(1, keepdims=True)
    tg, tu, td = (TENS[f"blk.{L}.ffn_{k}_exps.weight"] for k in ("gate", "up", "down"))
    for e in top:
        G = gguf.quants.dequantize(np.asarray(tg.data[e]), tg.tensor_type)  # 512 x 2048
        U = gguf.quants.dequantize(np.asarray(tu.data[e]), tu.tensor_type)
        Dn = gguf.quants.dequantize(np.asarray(td.data[e]), td.tensor_type)  # 2048 x 512
        h = silu(X @ G.T) * (X @ U.T)  # words x 512
        out = h @ Dn.T  # words x 2048
        contrib = (out @ OPV.T) * probs[:, e:e + 1]  # words x ops
        moe_table += contrib
        # notes: which words trigger it most (router prob), which ops it promotes for them
        trig = np.argsort(-probs[:, e])[:6]
        prom = np.argsort(-contrib[trig].sum(0))[:5]
        expert_notes.append({"layer": L, "expert": int(e), "code_pref_z": round(float(z[e]), 2),
                             "triggers": [WORDS[i] for i in trig], "promotes": [OPS[k] for k in prom]})
    log(f"layer {L}: code experts {top.tolist()} z={[round(float(z[e]), 1) for e in top]}")

# ---------------------------------------------------------------- (b) heads
head_notes = []
heads = []
for L in full_attn:
    V = deq(f"blk.{L}.attn_v.weight")  # 512 x 2048
    O = deq(f"blk.{L}.attn_output.weight")  # 2048 x 4096
    if V.shape[0] != 512:
        V = V.T
    if O.shape[0] != 2048:
        O = O.T
    for hq in range(16):
        kv = hq // 8
        Vh = V[kv * 256:(kv + 1) * 256]  # 256 x 2048
        Oh = O[:, hq * 256:(hq + 1) * 256]  # 2048 x 256
        def ov(x):
            return (x @ Vh.T) @ Oh.T
        # bracket test
        br_out = np.stack([OUTR[BR_TOK[c]] for _, c in BRACKETS])  # 3 closers x 2048
        hits = 0
        for k, (o_, c_) in enumerate(BRACKETS):
            y = ov(rmsn(EMB[BR_TOK[o_]]))
            sc = br_out @ y
            hits += int(np.argmax(sc) == k)
        # description words -> python vs english output mass
        Y = ov(X)  # words x 2048
        py = Y @ np.stack([OUTR[i] for i in PY_TOK]).T
        en = Y @ np.stack([OUTR[i] for i in EN_TOK]).T
        pyshare = float((py.mean(1) - en.mean(1)).mean() / (np.abs(Y).mean() + 1e-8))
        heads.append((L, hq, hits, pyshare, Y @ OPV.T))
    log(f"attention layer {L} done")

heads.sort(key=lambda h: (-h[2], -h[3]))
bracket_heads = [(L, h, b, round(p, 3)) for L, h, b, p, _ in heads if b == 3]
by_py = sorted(heads, key=lambda h: -h[3])[:8]
attn_table = sum(h[4] for h in by_py)

for name, tab in (("deep-moe", moe_table), ("deep-attn", attn_table), ("deep-both", None)):
    if tab is None:
        zm = (moe_table - moe_table.mean(0)) / (moe_table.std(0) + 1e-8)
        za = (attn_table - attn_table.mean(0)) / (attn_table.std(0) + 1e-8)
        tab = zm + za
    S = (tab - tab.mean(0)) / (tab.std(0) + 1e-8)
    table = {w: [round(float(x), 2) for x in S[i]] for i, w in enumerate(WORDS)}
    json.dump({"ops": OPS, "table": table}, open(os.path.join(HERE, "data", f"embed_prior-{name}.json"), "w"))
    print(name)
    embed_gguf.show(table, OPS)

json.dump({"experts": expert_notes, "bracket_heads": bracket_heads,
           "python_heads": [(L, h, b, round(p, 4)) for L, h, b, p, _ in by_py]},
          open(os.path.join(HERE, "results", "deep-qwen4-notes.json"), "w"), indent=1)
print("heads mapping all three openers to their own closer:", len(bracket_heads), "of", len(heads))
print("top Python-output heads (layer, head, bracket hits, score):", [(L, h, b, round(p, 3)) for L, h, b, p, _ in by_py])
print("strongest code experts:")
for n in sorted(expert_notes, key=lambda n: -n["code_pref_z"])[:12]:
    print("  ", n)
log("done")
