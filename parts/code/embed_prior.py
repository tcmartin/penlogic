"""Read Qwen3.5-0.8B's token-embedding matrix (no forward pass) and ask:
does it know which Python operation a description word calls for?

For each description word and each DSL operation we take the cosine between
the word's embedding and the embedding of the operation's Python spelling
(" sorted", " upper", " %" ...). Qwen ties input and output embeddings, so
this is also the unembedding. The result is a small word -> operation table
(data/embed_prior.json) that needs no model at run time.

Evaluation (dev only): for each dev task, rank all operations by
  (a) the naive-Bayes prior from prior.py (leave-one-out),
  (b) the embedding table alone,
  (c) both combined,
and measure how well each ranks the operations actually used in the dev
reference solution (mean ROC AUC over tasks).

Run with the venv python (torch + safetensors + transformers tokenizer).
"""
import glob
import json
import math
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import prior  # noqa: E402
import tasks  # noqa: E402

SNAP = glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/*/"))[0]

# Python spellings of each prior feature (taken from prior.CALLS/BINOPS/CMPS)
def spellings():
    sp = {}
    for call, feats in prior.CALLS.items():
        for f in feats:
            sp.setdefault(f, set()).add(call)
    sym = {"Add": "+", "Sub": "-", "Mult": "*", "Div": "/", "FloorDiv": "//", "Mod": "%", "Pow": "**",
           "BitAnd": "&", "BitOr": "|", "BitXor": "^", "LShift": "<<", "RShift": ">>",
           "Eq": "==", "NotEq": "!=", "Lt": "<", "Gt": ">", "LtE": "<=", "GtE": ">=", "In": "in",
           "NotIn": "not in"}
    for k, feats in list(prior.BINOPS.items()) + list(prior.CMPS.items()):
        for f in feats:
            sp.setdefault(f, set()).add(sym[k])
    extra = {"and": "and", "or": "or", "not": "not", "neg": "-", "ifelse": "if", "first": "[0]",
             "last": "[-1]", "rev": "[::-1]", "loop": "for", "evens": "[::2]", "odds": "[1::2]",
             "take": "[:", "drop": "[1:]", "tail": "[1:]", "init": "[:-1]", "slice": "[:",
             "index": "[", "getkey": "[", "hof:map": "for", "hof:filter": "if"}
    for f, s in extra.items():
        sp.setdefault(f, set()).add(s)
    return sp


def build():
    import torch
    from safetensors import safe_open
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP)
    idx = json.load(open(os.path.join(SNAP, "model.safetensors.index.json")))
    name = "model.language_model.embed_tokens.weight"
    with safe_open(os.path.join(SNAP, idx["weight_map"][name]), "pt") as fh:
        E = fh.get_tensor(name).float()
    E = E - E.mean(0, keepdim=True)  # remove the common direction shared by all tokens

    def vec(text):
        ids = tok(" " + text, add_special_tokens=False)["input_ids"]
        v = E[ids].mean(0)
        return v / (v.norm() + 1e-8)

    vocab = set()
    for _, text, name_, _ in prior.corpus(include_dev=True):
        vocab |= prior.words(text, name_)
    for t in tasks.load("humaneval") + tasks.load("mbpp"):
        vocab |= prior.words(t.description, t.name)  # words only; no labels from held-out
    vocab = sorted(vocab)
    sp = spellings()
    ops = sorted(sp)
    W = torch.stack([vec(w) for w in vocab])
    O = torch.stack([torch.stack([vec(s) for s in sorted(sp[o])]).mean(0) for o in ops])
    O = O / O.norm(dim=1, keepdim=True)
    S = W @ O.T  # words x ops cosine
    # z-score each op column so ops are comparable
    S = (S - S.mean(0, keepdim=True)) / (S.std(0, keepdim=True) + 1e-8)
    table = {w: [round(float(x), 2) for x in S[i]] for i, w in enumerate(vocab)}
    out = {"ops": ops, "table": table}
    json.dump(out, open(os.path.join(HERE, "data", "embed_prior.json"), "w"))
    print("words", len(vocab), "ops", len(ops))
    for w in ["vowel", "uppercase", "reverse", "remainder", "largest", "duplicate", "palindrome",
              "square", "average", "binary", "lowercase", "smallest"]:
        if w in table:
            row = table[w]
            top = sorted(range(len(ops)), key=lambda k: -row[k])[:4]
            print(f"  {w:12s} -> " + ", ".join(f"{ops[k]} {row[k]:.1f}" for k in top))


def auc(scores, pos):
    p = [s for o, s in scores.items() if o in pos]
    n = [s for o, s in scores.items() if o not in pos]
    if not p or not n:
        return None
    win = sum((a > b) + 0.5 * (a == b) for a in p for b in n)
    return win / (len(p) * len(n))


def evaluate():
    emb = json.load(open(os.path.join(HERE, "data", "embed_prior.json")))
    ops, table = emb["ops"], emb["table"]
    P = prior.Prior.load()
    res = {"nb": [], "emb": [], "both": []}
    for t in tasks.load("humaneval") + tasks.load("mbpp"):
        if t.split != "dev":
            continue
        code = t.prompt + t._reference if t.bench == "humaneval" else t._reference
        pos = prior.code_features(code)[0] & set(ops)
        ws = prior.words(t.description, t.name)
        nb = P.probs(ws, exclude=f"{t.bench}/{t.task_id}")
        rows = [table[w] for w in ws if w in table]
        e = {o: (sum(sorted((r[k] for r in rows), reverse=True)[:2]) / 2 if rows else 0.0)
             for k, o in enumerate(ops)}
        nbl = {o: math.log(nb.get(o, 0.01) / (1 - nb.get(o, 0.01) + 1e-9)) for o in ops}
        for key, sc in (("nb", nbl), ("emb", e), ("both", {o: nbl[o] + 0.5 * e[o] for o in ops})):
            a = auc(sc, pos)
            if a is not None:
                res[key].append(a)
    for k, v in res.items():
        print(f"dev mean AUC {k:5s}: {sum(v) / len(v):.3f} over {len(v)} tasks")


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        evaluate()
