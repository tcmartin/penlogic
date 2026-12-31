"""Read word embeddings from three Qwen GGUF files and export discrete facts only.

Outputs (no dense vectors are saved):
  neighbors.json   word -> 20 nearest words, ranked by agreement across the models
  toolpath.json    word -> direct-path score toward the <tool_call> token (Qwen3.8, Qwen4)
  tokens.json      facts about the tokenizer (digits, special tokens)
"""
import json, re, sys, time
from pathlib import Path
import numpy as np, gguf

MODELS = {
    "qwen3.5-0.8b": "/home/trevor/Projects/Research/no-neural-bbh/gguf/qwen3.5-0.8b-bf16.gguf",
    "qwen3.8-27b": "/srv/ai/models/qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_M.gguf",
    "qwen4-35b-a3b": next(Path("/srv/ai/models/qwen4-35b-a3b/UD-IQ4_XS").glob("*00001*.gguf")),
}
DICT = {w.strip() for w in open("/usr/share/dict/american-english") if re.fullmatch(r"[a-z]{2,}", w.strip())}


def rows(t, idx):
    data = t.data[idx]
    out = gguf.dequantize(data, t.tensor_type) if t.tensor_type not in (gguf.GGMLQuantizationType.F32,) else data
    return np.asarray(out, dtype=np.float32).reshape(len(idx), -1)


def load(path):
    r = gguf.GGUFReader(path)
    f = r.fields["tokenizer.ggml.tokens"]
    toks = [bytes(f.parts[k]).decode("utf8", "replace") for k in f.data]
    tensors = {t.name: t for t in r.tensors}
    return r, toks, tensors


def main():
    vocab, embs, facts, tool = None, {}, {}, {}
    for name, path in MODELS.items():
        t0 = time.time()
        r, toks, T = load(path)
        index = {tok[1:]: i for i, tok in enumerate(toks) if tok.startswith("Ġ") and tok[1:] in DICT}
        vocab = set(index) if vocab is None else vocab & set(index)
        facts[name] = dict(
            vocab=len(toks),
            multi_digit_tokens=sum(bool(re.fullmatch(r"\d{2,}", x)) for x in toks),
            special=[x for x in toks if x.startswith("<") and x.endswith(">") and ("tool" in x or "think" in x or "im_" in x or "function" in x)][:40],
        )
        embs[name] = (index, T)
        print(name, "english single-token words", len(index), "load", round(time.time() - t0, 1), flush=True)
    words = sorted(vocab)
    print("shared words", len(words), flush=True)
    ranks = {}
    for name, (index, T) in list(embs.items()):
        t0 = time.time()
        E = rows(T["token_embd.weight"], [index[w] for w in words])
        E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
        top = np.zeros((len(words), 40), dtype=np.int32)
        for s in range(0, len(words), 2048):
            S = E[s:s + 2048] @ E.T
            for j in range(S.shape[0]):
                S[j, s + j] = -9
            top[s:s + 2048] = np.argpartition(-S, 40, axis=1)[:, :40]
            part = np.take_along_axis(S, top[s:s + 2048], 1)
            order = np.argsort(-part, axis=1)
            top[s:s + 2048] = np.take_along_axis(top[s:s + 2048], order, 1)
        ranks[name] = top
        print(name, "neighbors", round(time.time() - t0, 1), "s", flush=True)
        if "output.weight" in T and "output_norm.weight" not in T:
            facts[name]["direct_path"] = "skipped: output head uses " + ", ".join(k for k in T if k.startswith("output_hc"))
        if "output.weight" in T and "output_norm.weight" in T:
            _, toks, _ = load(MODELS[name])
            tid = toks.index("<tool_call>")
            g = np.asarray(T["output_norm.weight"].data, dtype=np.float32).ravel()
            Eraw = rows(T["token_embd.weight"], [index[w] for w in words])
            Eraw = Eraw / np.sqrt((Eraw ** 2).mean(1, keepdims=True) + 1e-6) * g
            u = rows(T["output.weight"], [tid]).ravel()
            score = Eraw @ u
            tool[name] = {w: round(float((v - score.mean()) / score.std()), 3) for w, v in zip(words, score)}
            del Eraw
        del embs[name]
    # Agreement: a neighbor scores 1/(rank+5) in each model that lists it.
    out = {}
    for i, w in enumerate(words):
        votes = {}
        for top in ranks.values():
            for r_, j in enumerate(top[i]):
                votes[j] = votes.get(j, 0) + 1 / (r_ + 5)
        best = sorted(votes, key=lambda j: -votes[j])[:20]
        out[w] = [[words[j], round(votes[j], 3)] for j in best]
    Path("neighbors.json").write_text(json.dumps(out, separators=(",", ":")))
    Path("toolpath.json").write_text(json.dumps(tool, separators=(",", ":")))
    Path("tokens.json").write_text(json.dumps(facts, indent=1))
    print("done", len(out), flush=True)


if __name__ == "__main__":
    main()
