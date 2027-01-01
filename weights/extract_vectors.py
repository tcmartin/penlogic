"""Word vectors from model weights for the ICL library's feature maps (weights only, nothing runs).

For every lowercase or capitalised dictionary word that is a single token (with a leading space) in the
Qwen3.5 vocabulary, and in Glimmer's vocabulary, read:
  - Qwen3.5-0.8B's tied embedding row (1024, BF16),
  - Glimmer 1.5's input embedding row (6656, Q4_K), reduced to 256 dimensions by PCA over these words,
  - Glimmer's output-head row, reduced the same way.
Writes data/wordvec.npz (words, q08 float16, glim float16, glimout float16, freq rank).
"""
import sys, re, numpy as np
sys.path.insert(0, "/home/trevor/Projects/Research/nonneural-lm/mechanisms-deep")
import common as C

words = set()
for line in open("/usr/share/dict/american-english", encoding="utf8", errors="ignore"):
    w = line.strip()
    if re.fullmatch(r"[A-Za-z]{1,16}", w):
        words.add(w)
qv = C.qwen_vocab()
qidx = {s: i for i, s in enumerate(qv)}
import json
gv = json.load(open("/home/trevor/Projects/Research/nonneural-lm/mechanisms-deep/cache/vocab_glimmer.json"))
gidx = {s: i for i, s in enumerate(gv)}
freq = C.train_freq()
keep = []
for w in sorted(words):
    t = "Ġ" + w
    if t in qidx and t in gidx:
        keep.append((w, qidx[t], gidx[t]))
# also the bare (no-space) single letters and digits, useful for letter/digit tasks
for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789":
    if ch in qidx and ch in gidx:
        keep.append(("#" + ch, qidx[ch], gidx[ch]))
print(len(keep), "words", flush=True)
W = [k[0] for k in keep]
qi = np.array([k[1] for k in keep]); gi = np.array([k[2] for k in keep])
order = np.argsort(qi)
E = C.tensor(C.Q08, "token_embd.weight", rows=np.sort(qi))
q08 = np.empty_like(E); q08[order] = E
print("q08", q08.shape, flush=True)

def glim(name):
    out = np.empty((len(gi), 6656), np.float32)
    o = np.argsort(gi); srt = gi[o]
    for s in range(0, len(srt), 2000):
        out[o[s:s + 2000]] = C.tensor(C.GLIM, name, rows=srt[s:s + 2000])
    mu = out.mean(0)
    out -= mu
    X = out
    # randomized PCA (Halko et al.): a range finder with 2 power iterations, then an SVD of the small matrix
    rng = np.random.default_rng(0)
    Y = X @ rng.normal(size=(X.shape[1], 320)).astype(np.float32)
    for _ in range(2):
        Y, _ = np.linalg.qr(Y)
        Y = X @ (X.T @ Y)
    Qm, _ = np.linalg.qr(Y)
    B = Qm.T @ X
    _, S, Vt = np.linalg.svd(B, full_matrices=False)
    P = Vt[:256]
    Z = X @ P.T
    ev = float((Z ** 2).sum() / (X ** 2).sum())
    print(name, "pca256 var", round(float(ev), 3), flush=True)
    return Z.astype(np.float16), float(ev)

g, ge = glim("token_embd.weight")
go, goe = glim("output.weight")
rank = np.argsort(np.argsort(-freq[qi]))
np.savez_compressed("data/wordvec.npz", words=np.array(W), q08=q08.astype(np.float16), glim=g, glimout=go,
                    rank=rank, qid=qi, gid=gi, glim_var=ge, glimout_var=goe)
print("saved")
