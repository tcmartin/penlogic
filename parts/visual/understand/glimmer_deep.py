"""Deeper layers of Muse Glimmer 1.5's vision encoder, read from the GGUF on the CPU (no model run).
1. Attention heads, every layer: OV circuit (what a head writes when it attends: does it copy its
   input, measured by the share of positive eigenvalue mass of W_V W_O) and, for layer 0, the
   QK circuit on the position table (local or global: correlation of attention logit with distance).
2. MLP neurons of the first layer: the pixel pattern that drives each neuron (its input weights
   pulled back through the patch filters), split into brightness/colour and spatial frequency.
3. 'Logit lens' for the last layer's MLP neurons: each neuron's output direction, through the
   final norm scale and the projector (linearised: two GELU slopes of 1/2), compared with the
   language model's token embeddings. The nearest tokens name what the neuron adds."""
import json, os, sys, numpy as np, gguf
from scipy.fft import dct

V = "/srv/ai/models/muse-glimmer-1.5-30b/mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
LM = "/srv/ai/models/muse-glimmer-1.5-30b/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
OUT = "/home/trevor/Projects/Research/nonneural-visual/understand"
H, DH = 16, 96

def loader(path):
    r = gguf.GGUFReader(path)
    T = {t.name: t for t in r.tensors}
    def get(name, rows=None):
        t = T[name]
        data = t.data if rows is None else t.data[rows]
        if t.tensor_type.name in ("F32", "F16"):
            return np.array(data, dtype=np.float32)
        if t.tensor_type.name == "BF16":
            raw = np.array(data).view(np.uint16).astype(np.uint32) << 16
            shp = tuple(int(x) for x in reversed(t.shape)) if rows is None else (-1, int(t.shape[0]))
            return raw.view(np.float32).reshape(shp)
        return gguf.quants.dequantize(np.array(data), t.tensor_type).astype(np.float32)
    return r, T, get

def gelu_slope(x=0.0):
    return 0.5

if __name__ == "__main__":
    rv, TV, gv = loader(V)
    nblk = 1 + max(int(n.split(".")[2]) for n in TV if n.startswith("v.blk."))
    res = {"layers": nblk}
    # 1. OV circuits, all layers
    ov = []
    for L in range(nblk):
        Wv = gv(f"v.blk.{L}.attn_v.weight"); Wo = gv(f"v.blk.{L}.attn_out.weight")     # (out, in) in numpy order
        g1 = gv(f"v.blk.{L}.ln1.weight")
        row = []
        for h in range(H):
            A = (Wv[h * DH:(h + 1) * DH] * g1[None])                      # (96, 1536): residual -> head value
            B = Wo[:, h * DH:(h + 1) * DH]                                 # (1536, 96): head -> residual
            M = A @ B                                                      # (96,96) has the same nonzero eigenvalues as B @ A
            ev = np.linalg.eigvals(M)
            row.append(float(ev.real.sum() / (np.abs(ev).sum() + 1e-12)))   # +1: pure copy, -1: pure suppression
        ov.append(row)
    ov = np.array(ov)
    res["ov_copy_score_by_layer_median"] = np.round(np.median(ov, 1), 2).tolist()
    res["ov_heads_copying_over_0.5"] = int((ov > 0.5).sum()); res["ov_heads_suppressing_below_-0.5"] = int((ov < -0.5).sum())
    # QK of layer 0 on the position table: logit as a function of grid distance
    pos = gv("v.position_embd.weight"); g = int(np.sqrt(len(pos)))
    Wq = gv("v.blk.0.attn_q.weight"); Wk = gv("v.blk.0.attn_k.weight"); g1 = gv("v.blk.0.ln1.weight")
    pn = (pos - pos.mean(1, keepdims=True)) / pos.std(1, keepdims=True) * g1
    yy, xx = np.divmod(np.arange(g * g), g)
    dist = np.hypot(yy[:, None] - yy[None], xx[:, None] - xx[None])
    qk = []
    for h in range(H):
        q = pn @ Wq[h * DH:(h + 1) * DH].T; k = pn @ Wk[h * DH:(h + 1) * DH].T
        S = q @ k.T / np.sqrt(DH)
        S = S - S.mean(1, keepdims=True)
        P = np.exp(S - S.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
        qk.append({"head": h, "corr_logit_vs_distance": round(float(np.corrcoef(S.ravel(), dist.ravel())[0, 1]), 3),
                   "mean_attention_distance_patches": round(float((P * dist).sum(1).mean()), 2)})
    res["layer0_qk_on_positions"] = qk
    # 2. first-layer MLP neurons: pixel pattern = patch filters^T @ (ln-scaled input weights)
    pe = gv("v.patch_embd.weight") + gv("v.patch_embd.weight.1")          # (1536, 3, 14, 14)
    k = pe.shape[-1]
    up = gv("v.blk.0.ffn_up.weight") * gv("v.blk.0.ln2.weight")[None]     # (8960, 1536)
    pix = (up @ pe.reshape(len(pe), -1)).reshape(-1, 3, k, k)              # driving pixel pattern per neuron
    OPP = np.array([[1, 1, 1], [1, -1, 0], [1, 1, -2]], float); OPP /= np.linalg.norm(OPP, axis=1, keepdims=True)
    o = np.einsum("oc,ncij->noij", OPP, pix)
    C = dct(dct(o, norm="ortho", axis=2), norm="ortho", axis=3)
    e = C ** 2; tot = e.sum((1, 2, 3))
    colour_share = e[:, 1:].sum((1, 2, 3)) / tot
    u = np.arange(k); rad = np.hypot(u[:, None], u[None]) / (2 * k)
    freq = (e.sum(1) * rad).sum((1, 2)) / e.sum((1, 2, 3))
    res["layer0_mlp_neurons"] = {"n": int(len(pix)), "colour_share_quartiles": np.round(np.percentile(colour_share, [25, 50, 75]), 3).tolist(),
                                 "share_mostly_colour_over_0.5": round(float((colour_share > 0.5).mean()), 3),
                                 "mean_frequency_cycles_per_px_quartiles": np.round(np.percentile(freq, [25, 50, 75]), 3).tolist()}
    np.save("/srv/ai/projects/nonneural-visual/banks/glimmer_l0_neuron_pixels.npy", pix.astype(np.float16))
    # 3. logit lens of last-layer MLP neurons
    down = gv(f"v.blk.{nblk - 1}.ffn_down.weight")                         # (1536, 8960)
    post = gv("v.post_ln.weight")
    m0 = gv("mm.0.weight"); m1 = gv("mm.1.weight"); m2 = gv("mm.2.weight")
    if m0.shape[1] != 6144: m0 = m0.T
    if m1.shape[1] != m0.shape[0]: m1 = m1.T
    if m2.shape[1] != m1.shape[0]: m2 = m2.T
    norms = np.linalg.norm(down, axis=0)
    pick = np.argsort(-norms)[:int(os.environ.get("NNEUR", 400))]
    d = down[:, pick] * post[:, None]                                      # (1536, n)
    x = np.concatenate([d] * 4, 0)                                         # the same feature in all 4 positions of a 2x2 group
    y = m2 @ (gelu_slope() * (m1 @ (gelu_slope() * (m0 @ x))))             # (6656, n), linearised
    del m0, m1, m2
    y /= np.linalg.norm(y, axis=0, keepdims=True)
    rl, TL, gl = loader(LM)
    toks = rl.fields["tokenizer.ggml.tokens"]
    vocab = [bytes(toks.parts[i]).decode("utf-8", "replace") for i in toks.data]
    name = "token_embd.weight"          # the projector writes into the input-embedding space
    nv = int(TL[name].shape[1])
    best_s = np.full((y.shape[1], 8), -9.0, np.float32); best_i = np.zeros((y.shape[1], 8), np.int64)
    for s in range(0, nv, 8192):
        E = gl(name, slice(s, min(s + 8192, nv)))                          # (rows, 6656)
        E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
        S = (E @ y).T                                                      # (n, rows)
        allS = np.concatenate([best_s, S], 1); allI = np.concatenate([best_i, np.arange(s, s + S.shape[1])[None].repeat(len(S), 0)], 1)
        o = np.argsort(-allS, 1)[:, :8]
        best_s = np.take_along_axis(allS, o, 1); best_i = np.take_along_axis(allI, o, 1)
    table = [{"neuron": int(pick[j]), "cos": [round(float(v), 3) for v in best_s[j, :5]], "tokens": [vocab[i] for i in best_i[j, :5]]} for j in range(len(pick))]
    res["logit_lens_matrix"] = name
    res["logit_lens_top_cos_quartiles"] = np.round(np.percentile(best_s[:, 0], [25, 50, 75]), 3).tolist()
    json.dump(table, open(f"{OUT}/glimmer_neuron_tokens.json", "w"), indent=0, ensure_ascii=False)
    json.dump(res, open(f"{OUT}/glimmer_deep.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "layer0_qk_on_positions"}, indent=0))
    print("qk", [(q["head"], q["corr_logit_vs_distance"], q["mean_attention_distance_patches"]) for q in qk])
    for t in table[:40]:
        print(t["neuron"], t["cos"][0], t["tokens"])
