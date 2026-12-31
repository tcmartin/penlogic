"""Second try at naming Glimmer's last-layer vision neurons with text tokens, after the first try
gave only junk (whitespace, word pieces; median cosine 0.067). Changes: centre both sides (remove
the mean token embedding and its top 10 principal directions, which carry frequency rather than
meaning; remove the mean over neurons from the projected vectors), and compare with a control:
random directions sent through the same projector. If real neurons do not beat the control, the
static projection does not name concepts."""
import json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glimmer_deep import loader, V, LM

if __name__ == "__main__":
    rv, TV, gv = loader(V)
    down = gv("v.blk.49.ffn_down.weight"); post = gv("v.post_ln.weight")
    m0 = gv("mm.0.weight"); m1 = gv("mm.1.weight"); m2 = gv("mm.2.weight")
    pick = np.argsort(-np.linalg.norm(down, axis=0))[:300]
    rng = np.random.default_rng(0)
    real = down[:, pick] * post[:, None]
    base = down[:, pick]
    ctrl = rng.standard_normal(base.shape) * (np.linalg.norm(base, axis=0) / np.sqrt(len(base)))[None] * post[:, None]   # random directions, same sizes
    def proj(d):
        x = np.concatenate([d] * 4, 0)
        return m2 @ (0.5 * (m1 @ (0.5 * (m0 @ x))))
    Y = np.concatenate([proj(real), proj(ctrl)], 1)                      # (6656, 600)
    Y -= Y.mean(1, keepdims=True)
    rl, TL, gl = loader(LM)
    toks = rl.fields["tokenizer.ggml.tokens"]
    vocab = [bytes(toks.parts[i]).decode("utf-8", "replace") for i in toks.data]
    nv = int(TL["token_embd.weight"].shape[1])
    # pass 1: mean and top principal directions of the token table (sampled rows)
    rows = np.sort(rng.choice(nv, 5000, replace=False))
    Es = gl("token_embd.weight", rows)
    mu = Es.mean(0); _, _, Vt = np.linalg.svd(Es - mu, full_matrices=False); top = Vt[:10]
    del Es
    def clean(A):
        A = A - mu; A = A - (A @ top.T) @ top
        return A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-9)
    Yc = clean(Y.T)                                                        # (600, 6656)
    best_s = np.full((len(Yc), 5), -9.0, np.float32); best_i = np.zeros((len(Yc), 5), np.int64)
    for s in range(0, nv, 8192):
        E = clean(gl("token_embd.weight", slice(s, min(s + 8192, nv))))
        S = Yc @ E.T
        allS = np.concatenate([best_s, S], 1); allI = np.concatenate([best_i, np.arange(s, s + S.shape[1])[None].repeat(len(S), 0)], 1)
        o = np.argsort(-allS, 1)[:, :5]
        best_s = np.take_along_axis(allS, o, 1); best_i = np.take_along_axis(allI, o, 1)
    n = len(pick)
    res = {"real_top_cos_quartiles": np.round(np.percentile(best_s[:n, 0], [25, 50, 75]), 3).tolist(),
           "control_top_cos_quartiles": np.round(np.percentile(best_s[n:, 0], [25, 50, 75]), 3).tolist()}
    table = [{"neuron": int(pick[j]), "cos": round(float(best_s[j, 0]), 3), "tokens": [vocab[i].replace("Ġ", " ") for i in best_i[j]]} for j in range(n)]
    table.sort(key=lambda t: -t["cos"])
    json.dump({"summary": res, "neurons": table}, open("/home/trevor/Projects/Research/nonneural-visual/understand/glimmer_lens2.json", "w"), indent=0, ensure_ascii=False)
    print(json.dumps(res))
    for t in table[:40]:
        print(t["neuron"], t["cos"], t["tokens"])
