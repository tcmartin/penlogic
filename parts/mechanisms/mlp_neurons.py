"""MLP neurons as key -> value memories, read from the weights only.

For each neuron n in layer L:
  value side: z-scored logits over the shared token subset of  W_U (s_out * s_post * W_down[:, n])
  key side (only meaningful in early layers): activation of the neuron on each token's own normalized
           embedding, act = gelu(gate . x) * (up . x) with x = rms(e) * s_ffn_norm. Tokens with a large
           positive act push the top promoted tokens (tp_*); tokens with a large negative act push the
           most suppressed ones (tn_* pairs with bot_*). Activations are z-scored per neuron.
Neurons are labelled by what their top promoted tokens look like.

Usage: mlp_neurons.py MODEL L1,L2,...   (MODEL in glimmer, q08)
Output: cache/mlp_<model>_L<L>.npz with top promoted/suppressed ids and z, top trigger ids and acts.
"""
import sys, time, os
import numpy as np
from common import *

MODEL = sys.argv[1]
LAYERS = [int(x) for x in sys.argv[2].split(",")]
TRIG_MAX_LAYER = int(sys.argv[3]) if len(sys.argv) > 3 else 6
t0 = time.time()


def log(*a):
    print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)


q, g, strs = shared_subset(12000)
if MODEL == "glimmer":
    P, ids, act_fn = GLIM, g, "gelu"
else:
    P, ids, act_fn = Q08, q, "silu"
order = np.argsort(ids); inv = np.argsort(order)
E = tensor(P, "token_embd.weight", rows=ids[order])[inv]
U = tensor(P, "output.weight", rows=ids[order])[inv] if has(P, "output.weight") else E.copy()
s_out = tensor(P, "output_norm.weight")
U = U * s_out
U -= U.mean(0)
X0 = rms(E)
log("E", E.shape, "s_out mean", float(s_out.mean()))
K = 10


def gelu(x):
    return 0.5 * x * (1 + np.tanh(0.7978845608 * (x + 0.044715 * x ** 3)))


def silu(x):
    return x / (1 + np.exp(-x))


for L in LAYERS:
    down = tensor(P, f"blk.{L}.ffn_down.weight")          # (d, F)
    post = tensor(P, f"blk.{L}.post_ffw_norm.weight") if has(P, f"blk.{L}.post_ffw_norm.weight") else None
    if post is not None:
        down = down * post[:, None]
    F = down.shape[1]
    top_i = np.zeros((F, K), np.int32); top_z = np.zeros((F, K), np.float16)
    bot_i = np.zeros((F, 4), np.int32); bot_z = np.zeros((F, 4), np.float16)
    for c in range(0, F, 2048):
        Pm = U @ down[:, c:c + 2048]                        # (n, chunk)
        Pm = (Pm - Pm.mean(0)) / (Pm.std(0) + 1e-9)
        ti, tz = topk_rows(Pm.T, K); bi, bz = topk_rows(-Pm.T, 4)
        top_i[c:c + 2048], top_z[c:c + 2048] = ti, tz
        bot_i[c:c + 2048], bot_z[c:c + 2048] = bi, -bz
    del down
    log(f"L{L} value side done, F={F}, median top1 z {np.median(top_z[:,0].astype(float)):.2f}")
    out = dict(top_i=top_i, top_z=top_z, bot_i=bot_i, bot_z=bot_z)
    if L <= TRIG_MAX_LAYER:
        fn = tensor(P, f"blk.{L}.ffn_norm.weight") if has(P, f"blk.{L}.ffn_norm.weight") else tensor(P, f"blk.{L}.post_attention_norm.weight")
        X = X0 * fn
        gate = tensor(P, f"blk.{L}.ffn_gate.weight"); up = tensor(P, f"blk.{L}.ffn_up.weight")   # (F, d)
        tp_i = np.zeros((F, K), np.int32); tp_a = np.zeros((F, K), np.float16)
        tn_i = np.zeros((F, K), np.int32); tn_a = np.zeros((F, K), np.float16)
        sharp = np.zeros(F, np.float32)
        for c in range(0, F, 2048):
            G = X @ gate[c:c + 2048].T; Uu = X @ up[c:c + 2048].T
            A = ((gelu(G) if act_fn == "gelu" else silu(G)) * Uu).T      # (chunk, n), signed
            sd = A.std(1) + 1e-9
            i1, a1 = topk_rows(A, K); i2, a2 = topk_rows(-A, K)
            tp_i[c:c + 2048], tp_a[c:c + 2048] = i1, a1 / sd[:, None]
            tn_i[c:c + 2048], tn_a[c:c + 2048] = i2, a2 / sd[:, None]
            sharp[c:c + 2048] = np.maximum(a1[:, 0], a2[:, 0]) / sd
        del gate, up
        out.update(tp_i=tp_i, tp_z=tp_a, tn_i=tn_i, tn_z=tn_a, sharp=sharp)
        log(f"L{L} key side done")
    np.savez(f"cache/mlp_{MODEL}_L{L}.npz", **out)
log("done")
