"""Static wiring diagram: how strongly each sublayer's output space lines up with what later sublayers read.

For every writer matrix W (d x m: attention output, MLP/shared-expert down, DeltaNet output) we take its
top-32 left singular directions and values; for every reader matrix R (m x d: q, k, v, MLP gate/up,
router) its top-32 right singular directions and values. Norm scales are folded in (pre-norm weight into
readers, sandwich post-norm weight into writers for Glimmer). The composition score of writer w and a
later reader r is
    C = sum_ab (s_a t_b <u_a, v_b>)^2 / (sum_a s_a^2 * sum_b t_b^2) * d
so random, unrelated subspaces give about 1. Also records each writer's overlap with the unembedding's
top-64 directions and each reader's overlap with the embedding's top-64 directions (same scale).
Output: cache/comp_<model>.npz
"""
import sys, json, time
import numpy as np
from common import *

MODEL = sys.argv[1]
K = 32
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
P = {"glimmer": GLIM, "q08": Q08, "qwen4": QWEN4}[MODEL]
idx = json.load(open(f"cache/index_{os.path.basename(P)}.json"))
nl = 1 + max(int(k.split(".")[1]) for k in idx if k.startswith("blk."))
if MODEL == "qwen4":
    nl -= 1   # layer 40 is the MTP block
if MODEL == "q08":
    nl -= 1
rng = np.random.default_rng(0)


def topsub(W, side):
    """side='left': top left singular vectors of W (d x m); 'right': of R (m x d) right vectors. Randomized SVD."""
    A = W if side == "left" else W.T          # (d, m)
    Om = rng.standard_normal((A.shape[1], K + 16)).astype(np.float32)
    Y = A @ Om
    Y = A @ (A.T @ Y)                          # one power iteration
    Q, _ = np.linalg.qr(Y)
    B = Q.T @ A
    u, s, _ = np.linalg.svd(B, full_matrices=False)
    return (Q @ u[:, :K]).astype(np.float32), s[:K].astype(np.float32), float((A * A).sum())


def get(name):
    return tensor(P, name) if has(P, name) else None


writers, readers = [], []   # (layer, label, U(d,K), s, total energy)
for L in range(nl):
    b = f"blk.{L}."
    pre_attn = get(b + "attn_norm.weight"); pre_ffn = get(b + "ffn_norm.weight")
    if MODEL == "q08":
        pre_ffn = get(b + "post_attention_norm.weight")
    post_attn = get(b + "post_attention_norm.weight") if MODEL == "glimmer" else None
    post_ffn = get(b + "post_ffw_norm.weight")
    def R(name, pre):
        W = get(b + name)
        if W is None: return
        if pre is not None: W = W * pre[None, :]
        readers.append((L, name.replace(".weight", ""), *topsub(W, "right")))
    def Wr(name, post):
        W = get(b + name)
        if W is None: return
        if post is not None: W = W * post[:, None]
        writers.append((L, name.replace(".weight", ""), *topsub(W, "left")))
    for n in ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_qkv.weight", "attn_qkv_gate.weight"):
        R(n, pre_attn)
    for n in ("ffn_gate.weight", "ffn_up.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_gate_inp.weight"):
        R(n, pre_ffn)
    for n, post in (("attn_output.weight", post_attn), ("ssm_out.weight", post_attn), ("ffn_down.weight", post_ffn), ("ffn_down_shexp.weight", post_ffn)):
        Wr(n, post)
    if MODEL == "qwen4" and "--experts" in sys.argv:
        D = tensor(P, b + "ffn_down_exps.weight")          # (256, d, 512): writer = all routed experts together
        Dsum = D.transpose(1, 0, 2).reshape(D.shape[1], -1)
        writers.append((L, "ffn_down_exps(all)", *topsub(Dsum, "left"))); del D, Dsum
        G = tensor(P, b + "ffn_up_exps.weight")            # (256, 512, d)
        readers.append((L, "ffn_up_exps(all)", *topsub(G.reshape(-1, G.shape[2]), "right"))); del G
    log(f"L{L}: {len(writers)} writers, {len(readers)} readers so far")

# token-space references
q, g, strs = shared_subset(12000)
ids = g if MODEL == "glimmer" else q
order = np.argsort(ids); inv = np.argsort(order)
E = tensor(P, "token_embd.weight", rows=ids[order])[inv]
U = tensor(P, "output.weight", rows=ids[order])[inv] if has(P, "output.weight") else E.copy()
if has(P, "output_norm.weight"):
    U = U * tensor(P, "output_norm.weight")
def top_pcs(X, k=64):
    X = X - X.mean(0)
    w, v = np.linalg.eigh((X.T @ X).astype(np.float64))
    return v[:, np.argsort(-w)[:k]].astype(np.float32)
QU = top_pcs(U)
En = rms(E); QE = top_pcs(En)
d = E.shape[1]

nw, nr = len(writers), len(readers)
C = np.full((nw, nr), np.nan, np.float32)
for i, (Lw, lw, Uw, sw, ew) in enumerate(writers):
    for j, (Lr, lr, Ur, sr, er) in enumerate(readers):
        if Lr > Lw or (Lr == Lw and lw.startswith(("attn", "ssm")) and not lr.startswith(("attn",))):
            M = (sw[:, None] * (Uw.T @ Ur) * sr[None, :])
            C[i, j] = (M ** 2).sum() / ((sw ** 2).sum() * (sr ** 2).sum()) * d
w_out = np.array([np.linalg.norm(QU.T @ (Uw * sw)) ** 2 / (sw ** 2).sum() / 64 * d for (_, _, Uw, sw, _) in writers])
r_tok = np.array([np.linalg.norm(QE.T @ (Ur * sr)) ** 2 / (sr ** 2).sum() / 64 * d for (_, _, Ur, sr, _) in readers])
np.savez(f"cache/comp_{MODEL}.npz", C=C, w_layer=[w[0] for w in writers], w_label=[w[1] for w in writers],
         r_layer=[r[0] for r in readers], r_label=[r[1] for r in readers], w_out=w_out, r_tok=r_tok,
         w_energy=[w[4] for w in writers], r_energy=[r[4] for r in readers])
log("done", C.shape)
