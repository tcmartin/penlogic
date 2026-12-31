"""Attention OV circuits read from the weights, for Glimmer, Qwen3.5-0.8B and Qwen4.

For head h the OV circuit on the shared token subset T is
    M_h[a, b] = (W_U[b] * s_out) . (s_post * W_O,h W_V,kv(h) (s_in * e_a))
with centred embedding rows e_a and centred unembedding rows. M_h is never formed in full except
for the heads we keep; per-head statistics use the rank-dh factors.

Usage: ov_heads.py MODEL [n_tokens]
  MODEL in {glimmer, q08, qwen4}
Output: cache/ov_<model>_stats.json (per-head scores)
"""
import sys, json, time, os
import numpy as np
from common import *
import relations

MODEL = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 12000
t0 = time.time()
q, g, strs = shared_subset(12000)
q, g, strs = q[:N], g[:N], strs[:N]
idx = {s: i for i, s in enumerate(strs)}
rels = relations.build(strs)
print(MODEL, "relations:", {k: len(v) for k, v in rels.items()}, flush=True)


def log(*a):
    print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)


if MODEL == "glimmer":
    P = GLIM; ids = g
    nl, nh, nkv, dh = 52, 32, 2, 128
    layers = list(range(nl))
    out_scale = tensor(P, "output_norm.weight")
elif MODEL == "q08":
    P = Q08; ids = q
    nl = 24; nh, nkv, dh = 8, 2, 256
    layers = [3, 7, 11, 15, 19, 23]
    out_scale = tensor(P, "output_norm.weight")
elif MODEL == "qwen4":
    P = QWEN4; ids = q
    nh, nkv, dh = 16, 2, 256
    layers = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
    out_scale = None  # final norm acts on the 4 hyper-connection streams; ignored (see FINDINGS-DEEP)
log("out_scale", None if out_scale is None else (float(out_scale.mean()), float(out_scale.std())))

order = np.argsort(ids)  # gguf row access wants sorted indices for speed; restore order after
E = tensor(P, "token_embd.weight", rows=ids[order]); E = E[np.argsort(order)]
try:
    U = tensor(P, "output.weight", rows=ids[order]); U = U[np.argsort(order)]
except KeyError:
    U = E.copy()  # tied
log("E", E.shape, "U", U.shape)
E = rms(E); E -= E.mean(0)
if out_scale is not None:
    U = U * out_scale
U -= U.mean(0)

stats = []
nbands = 3
band_of = {L: min(nbands - 1, k * nbands // len(layers)) for k, L in enumerate(layers)}
Msum = np.zeros((nbands, N, N), np.float32)   # summed OV circuit per depth band (all heads, uniform weight)
for L in layers:
    an = tensor(P, f"blk.{L}.attn_norm.weight") if has(P, f"blk.{L}.attn_norm.weight") else np.ones(E.shape[1], np.float32)  # Qwen4: branch norm, not per-layer
    Wv = tensor(P, f"blk.{L}.attn_v.weight")           # (nkv*dh, d)
    Wo = tensor(P, f"blk.{L}.attn_output.weight")      # (d, nh*dh)
    try:
        post = tensor(P, f"blk.{L}.post_attention_norm.weight") if MODEL == "glimmer" else None
    except KeyError:
        post = None
    log(f"L{L} attn_norm mean {an.mean():.3f} Wv {Wv.shape} Wo {Wo.shape} post {None if post is None else round(float(post.mean()),3)}")
    Ev = (E * an) @ Wv.T                                # (n, nkv*dh)
    Uo = U if post is None else U * post
    Ball = Uo @ Wo                                       # (n, nh*dh)
    for kv in range(nkv):
        hs = range(kv * (nh // nkv), (kv + 1) * (nh // nkv))
        Bg = sum(Ball[:, h * dh:(h + 1) * dh] for h in hs)
        Msum[band_of[L]] += Ev[:, kv * dh:(kv + 1) * dh] @ Bg.T
    for h in range(nh):
        kv = h // (nh // nkv)
        A = Ev[:, kv * dh:(kv + 1) * dh]                # (n, dh)
        B = Ball[:, h * dh:(h + 1) * dh]                # (n, dh)
        # per-row statistics without the full matrix: row mean is zero-ish because U is centred
        C = (B.T @ B) / len(B)                          # (dh, dh) covariance of target factors
        rowstd = np.sqrt(np.einsum("ij,jk,ik->i", A, C, A) + 1e-12)
        diag = np.einsum("ij,ij->i", A, B)
        copy_z = diag / rowstd
        rec = {"layer": L, "head": h, "copy_z_mean": float(copy_z.mean()),
               "copy_z_med": float(np.median(copy_z)), "frac_copy_z>3": float((copy_z > 3).mean()),
               "gain": float(np.sqrt((A * A).sum(1)).mean() * np.sqrt((B * B).sum(1)).mean())}
        for name, pairs in rels.items():
            src = np.array([idx[a] for a, b in pairs]); tgt = np.array([idx[b] for a, b in pairs])
            R = A[src] @ B.T                            # (k, n)
            tv = R[np.arange(len(src)), tgt]
            rank = (R > tv[:, None]).sum(1)
            rec[name] = float((rank < 10).mean())
            rec[name + "_mrr"] = float((1.0 / (1 + rank)).mean())
        stats.append(rec)
    del Wv, Wo, Ev, Ball
    best = sorted([r for r in stats if r["layer"] == L], key=lambda r: -r["copy_z_mean"])[0]
    log(f"L{L} best copy head H{best['head']} z={best['copy_z_mean']:.2f}")

os.makedirs("cache", exist_ok=True)
json.dump({"model": MODEL, "n": N, "relations": {k: len(v) for k, v in rels.items()}, "heads": stats},
          open(f"cache/ov_{MODEL}_stats.json", "w"))
np.save(f"cache/ov_{MODEL}_bands.npy", Msum.astype(np.float16))
log("done")
