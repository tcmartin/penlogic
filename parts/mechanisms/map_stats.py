"""Global, per-layer statistics for the system maps (MAP-<model>.md). Weights only.

For every layer it records, where the tensors exist:
  - Frobenius norm and stable rank (||W||_F^2 / ||W||_2^2) of each matrix
  - "writes to output space": share of a writer matrix's energy that lies in the top-64 principal
    directions of the (centred, final-norm-scaled) unembedding over the shared 12,000-token subset;
    random directions would give 64/d
  - "reads from token space": share of a reader matrix's energy in the top-64 principal directions of
    the normalised input embeddings
  - norm-vector statistics (these set how strongly each sublayer writes in sandwich-norm models)
  - Gated DeltaNet decay timescales (from ssm_a and ssm_dt.bias, with zero input-dependent term)
  - Qwen4: router statistics on raw token input, expert norm spread, hyper-connection branch energies
Output: cache/map_<model>.json
"""
import sys, json, time
import numpy as np
from common import *

MODEL = sys.argv[1]
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)

P = {"glimmer": GLIM, "q08": Q08, "qwen4": QWEN4}[MODEL]
q, g, strs = shared_subset(12000)
ids = g if MODEL == "glimmer" else q
freq = train_freq()[q].astype(np.float64); wtok = freq / freq.sum()
order = np.argsort(ids); inv = np.argsort(order)
E = tensor(P, "token_embd.weight", rows=ids[order])[inv]
U = tensor(P, "output.weight", rows=ids[order])[inv] if has(P, "output.weight") else E.copy()
d = E.shape[1]
if has(P, "output_norm.weight"):
    U = U * tensor(P, "output_norm.weight")
Uc = U - U.mean(0); En = rms(E); Ec = En - En.mean(0)
def pcs(X):
    """Principal directions and singular values via the d x d Gram matrix (cheaper than a full SVD)."""
    w, v = np.linalg.eigh((X.T @ X).astype(np.float64))
    o = np.argsort(-w)
    return v[:, o].astype(np.float32), np.sqrt(np.maximum(w[o], 0))
VU, sU = pcs(Uc); VE, sE = pcs(Ec)
QU = VU[:, :64]; QE = VE[:, :64]
def erank(s):
    p = s ** 2 / (s ** 2).sum(); return float(np.exp(-(p * np.log(p + 1e-30)).sum()))
glob = {"d": d, "unembed_erank": erank(sU), "embed_erank": erank(sE),
        "embed_unembed_subspace_overlap": float(np.linalg.norm(QU.T @ QE) ** 2 / 64)}
if MODEL != "q08":
    # how close are input and output token vectors for the same token
    cs = (rms(E) * rms(U)).sum(1) / d
    glob["embed_unembed_cos_median"] = float(np.median(cs))
log("global", glob)
rng = np.random.default_rng(0)
EXP_SAMPLE = np.arange(0, 256, 8)   # expert statistics use every 8th expert (32 of 256) to bound run time


def stable_rank(W, iters=12):
    v = rng.standard_normal(W.shape[1]).astype(np.float32)
    for _ in range(iters):
        v = W.T @ (W @ v); v /= np.linalg.norm(v) + 1e-30
    s1 = np.linalg.norm(W @ v)
    return float((W * W).sum() / (s1 ** 2 + 1e-30))


def mat_stats(W, role):
    """W in numpy orientation (out, in)."""
    r = {"fro": float(np.linalg.norm(W)), "stable_rank": stable_rank(W), "shape": list(W.shape)}
    if role == "writer" and W.shape[0] == d:
        r["out_space_share"] = float(np.linalg.norm(QU.T @ W) ** 2 / np.linalg.norm(W) ** 2)
    if role == "reader" and W.shape[1] == d:
        r["tok_space_share"] = float(np.linalg.norm(W @ QE) ** 2 / np.linalg.norm(W) ** 2)
    return r


def vec_stats(v):
    return {"mean": float(v.mean()), "std": float(v.std()), "absmax": float(np.abs(v).max())}


READERS = ("attn_q.weight", "attn_k.weight", "attn_v.weight", "ffn_gate.weight", "ffn_up.weight", "attn_qkv.weight",
           "attn_qkv_gate.weight", "attn_gate.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ssm_beta_alpha.weight",
           "ssm_alpha.weight", "ssm_beta.weight", "indexer.q_proj.weight", "indexer.k_proj.weight", "ple_value.weight")
WRITERS = ("attn_output.weight", "ffn_down.weight", "ssm_out.weight", "ffn_down_shexp.weight")
idx = json.load(open(f"cache/index_{os.path.basename(P)}.json"))
nl = 1 + max(int(k.split(".")[1]) for k in idx if k.startswith("blk."))
layers = []
for L in range(nl):
    rec = {"layer": L}
    names = [k[len(f"blk.{L}."):] for k in idx if k.startswith(f"blk.{L}.")]
    rec["kind"] = "full_attention" if "attn_q.weight" in names else ("deltanet" if any(n.startswith("ssm_") for n in names) else "?")
    for n in sorted(names):
        if n.endswith("_exps.weight") or n == "ffn_gate_inp.weight" or n.startswith("hc_") or n.startswith("nextn.hc"):
            continue
        sh = idx[f"blk.{L}.{n}"][2]
        if n.endswith("norm.weight") or n in ("ssm_a", "ssm_dt.bias", "ffn_gate_inp_shexp.weight"):
            rec[n] = vec_stats(tensor(P, f"blk.{L}.{n}").ravel())
            continue
        if n in READERS or n in WRITERS or n in ("ple_key.weight", "nextn.eh_proj.weight"):
            W = tensor(P, f"blk.{L}.{n}")
            if W.ndim == 2:
                rec[n] = mat_stats(W, "writer" if n in WRITERS else "reader")
            del W
    if "ssm_a" in names:
        a = tensor(P, f"blk.{L}.ssm_a").ravel(); dt = tensor(P, f"blk.{L}.ssm_dt.bias").ravel()
        decay = np.exp(a * np.log1p(np.exp(dt)))
        rec["deltanet_decay"] = sorted([float(x) for x in decay])
        rec["deltanet_timescale_median"] = float(np.median(1 / (1 - decay + 1e-9)))
    if MODEL == "qwen4":
        R = tensor(P, f"blk.{L}.ffn_gate_inp.weight")             # (256, d)
        logits = En @ R.T
        top8 = np.argpartition(-logits, 8, 1)[:, :8]
        use = np.bincount(top8.ravel(), weights=np.repeat(wtok, 8), minlength=256); use /= use.sum()
        pz = use[use > 0]
        rec["router"] = {"usage_entropy_bits": float(-(pz * np.log2(pz)).sum()), "max_bits": 8.0,
                         "top_expert_share": float(use.max()), "experts_unused": int((use == 0).sum()),
                         "row_norm_cv": float(np.linalg.norm(R, axis=1).std() / np.linalg.norm(R, axis=1).mean()),
                         "tok_space_share": float(np.linalg.norm(R @ QE) ** 2 / np.linalg.norm(R) ** 2)}
        if L > 0:
            Rp = prevR / np.linalg.norm(prevR, axis=1, keepdims=True); Rn = R / np.linalg.norm(R, axis=1, keepdims=True)
            rec["router"]["max_cos_to_prev_layer_median"] = float(np.median((Rn @ Rp.T).max(1)))
        prevR = R
        ex = {}
        for n in ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"):
            W = tensor(P, f"blk.{L}.{n}", rows=EXP_SAMPLE)            # (32 sampled experts, out, in)
            fro = np.sqrt((W * W).sum((1, 2)))
            e = {"fro_mean": float(fro.mean()), "fro_cv": float(fro.std() / fro.mean())}
            if n == "ffn_down_exps.weight":
                e["out_space_share"] = float((np.einsum("dk,edm->ekm", QU, W) ** 2).sum() / (fro ** 2).sum())
                # mean pairwise cosine of experts' summed output direction profile (redundancy)
            else:
                e["tok_space_share"] = float((np.einsum("dk,emd->emk", QE, W) ** 2).sum() / (fro ** 2).sum())
            sr = [stable_rank(W[j]) for j in range(0, len(W), 4)]
            e["stable_rank_sample_mean"] = float(np.mean(sr))
            ex[n] = e
            del W
        rec["experts"] = ex
        hc = {}
        for part in ("attn", "ffn"):
            nw = tensor(P, f"blk.{L}.hc_{part}_norm.weight").reshape(4, d)
            Dn = tensor(P, f"blk.{L}.hc_{part}_down_inject.weight")       # (260, 8192)
            Up = tensor(P, f"blk.{L}.hc_{part}_up.weight")                # (8192, 256)
            Dn4 = Dn.reshape(Dn.shape[0], 4, d)
            hc[part] = {
                "norm_weight_absmean_per_branch": [float(np.abs(x).mean()) for x in nw],
                "bottleneck_reads_branch_energy": [float((Dn4[:256, s] ** 2).sum()) for s in range(4)],
                "inject_cols_read_branch_energy": [[float((Dn4[256 + j, s] ** 2).sum()) for s in range(4)] for j in range(Dn.shape[0] - 256)],
                "up_writes_branch_energy": [float((Up.reshape(4, d, -1)[s] ** 2).sum()) for s in range(4)],
                "up_out_space_share_per_branch": [float(np.linalg.norm(QU.T @ Up.reshape(4, d, -1)[s]) ** 2 / (Up.reshape(4, d, -1)[s] ** 2).sum()) for s in range(4)],
            }
        rec["hc"] = hc
    layers.append(rec)
    log(f"L{L} {rec['kind']}", {k: (v.get('out_space_share') or v.get('stable_rank')) for k, v in rec.items() if isinstance(v, dict) and 'fro' in v})
out = {"model": MODEL, "global": glob, "layers": layers}
if MODEL == "qwen4":
    nw = tensor(P, "output_hc_norm.weight").reshape(4, d)
    Dn = tensor(P, "output_hc_down.weight"); Up = tensor(P, "output_hc_up.weight")
    out["output_hc"] = {"norm_weight_absmean_per_branch": [float(np.abs(x).mean()) for x in nw],
                        "down_shape": list(Dn.shape), "up_shape": list(Up.shape),
                        "down_reads_branch_energy": [float((Dn.reshape(Dn.shape[0], 4, d)[:, s] ** 2).sum()) for s in range(4)],
                        "up_writes_branch_energy": [float((Up.reshape(4, d, -1)[s] ** 2).sum()) for s in range(4)]}
json.dump(out, open(f"cache/map_{MODEL}.json", "w"), indent=1)
log("done")
