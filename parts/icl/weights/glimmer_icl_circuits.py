"""Read Glimmer 1.5's in-context-learning circuits from its weights (nothing runs).

Step 1, previous-token heads. For every head, the QK circuit with rotary positions: a query token at position p
and key tokens at p-1 ... p-W. Layer 0's input is exactly the token (RMSNorm removes any embedding scale), so
layer 0 is read exactly; later layers assume the token still dominates the residual stream (a supported but
unproven hypothesis, MAP-muse-glimmer-1.5-30b.md). Both rotary layouts are tried (adjacent pairs 'norm',
split halves 'neox'); the right one is the one that gives sharp positional structure.

Step 2, induction heads by K-composition (Elhage et al. 2021, Olsson et al. 2022). For a previous-token head P
and a later head I, the key of I at position j reads what P wrote there: the OV image of the token at j-1. An
induction head's query for the current token t should match keys whose previous token is t:
    S[t, t'] = q_I(e_t) . k_I(post_P(OV_P e_t'))
Diagonal dominance of S (rank of S[t,t] within its row, z-score) is the static induction score.

Step 3, the gate of the relation heads read through task words (Glimmer has a sigmoid output gate per head,
computed from the current token's residual): which words open the antonym, plural and past-tense heads?

Writes results/glimmer_icl_circuits.json.
"""
import sys, json, time, os
import numpy as np
sys.path.insert(0, "/home/trevor/Projects/Research/nonneural-lm/mechanisms-deep")
from common import tensor, shared_subset, GLIM, rms

t0 = time.time()
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "glimmer_icl_circuits.json")
NL, NH, NKV, DH, D = 52, 32, 2, 128, 6656
BASE = 500000.0
W = 32
rng = np.random.default_rng(0)


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


q, g, strs = shared_subset(12000)
NT = int(os.environ.get("NT", "384"))
pick = np.sort(rng.choice(3000, NT, replace=False))  # frequent tokens
gid = g[pick]
E = tensor(GLIM, "token_embd.weight", rows=np.sort(gid))
E = E[np.argsort(np.argsort(gid))]
toks = [strs[i] for i in pick]
En = rms(E)
log("E", E.shape)

theta = BASE ** (-np.arange(0, DH, 2) / DH)  # 64 frequencies


def to_complex(x, layout):
    if layout == "norm":
        return x[..., 0::2] + 1j * x[..., 1::2]
    return x[..., :DH // 2] + 1j * x[..., DH // 2:]


def headnorm(x, w):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) * w


def qk_layer(L):
    an = tensor(GLIM, f"blk.{L}.attn_norm.weight")
    Wq = tensor(GLIM, f"blk.{L}.attn_q.weight"); Wk = tensor(GLIM, f"blk.{L}.attn_k.weight")
    qn = tensor(GLIM, f"blk.{L}.attn_q_norm.weight"); kn = tensor(GLIM, f"blk.{L}.attn_k_norm.weight")
    X = En * an
    Q = (X @ Wq.T).reshape(NT, NH, DH)
    K = (X @ Wk.T).reshape(NT, NKV, DH)
    return headnorm(Q, qn), headnorm(K, kn), (an, Wq, Wk, qn, kn)


def prev_token_scores(Q, K, layout):
    """For each head: mean attention on offset 1 and share of queries whose top key is offset 1, with keys at
    offsets 0..W drawn as random tokens; plus the mean-vector positional kernel's peak offset."""
    Qc = to_complex(Q, layout)  # (NT, NH, 64)
    Kc = to_complex(K, layout)  # (NT, NKV, 64)
    rot = np.exp(1j * np.outer(np.arange(W + 1), theta))  # (W+1, 64)
    res = []
    nq = min(NT, 192)
    keys = rng.integers(0, NT, size=(nq, W + 1))
    keys[:, 0] = np.arange(nq)  # offset 0 is the query token itself
    for h in range(NH):
        kv = h // (NH // NKV)
        qa = Qc[:nq, h]  # (nq, 64)
        kb = Kc[keys, kv]  # (nq, W+1, 64)
        s = np.real(np.einsum("qf,qwf,wf->qw", qa, np.conj(kb), rot)) / np.sqrt(DH)
        a = np.exp(s - s.max(1, keepdims=True)); a /= a.sum(1, keepdims=True)
        mq, mk = Qc[:, h].mean(0), Kc[:, kv].mean(0)
        kern = np.real((mq * np.conj(mk))[None] * rot).sum(1) / np.sqrt(DH)
        res.append({"head": h, "att1": float(a[:, 1].mean()), "top1": float((a.argmax(1) == 1).mean()),
                    "att0": float(a[:, 0].mean()), "kernel_peak": int(np.argmax(kern)), "kernel": [round(float(x), 3) for x in kern[:8]]})
    return res


out = {"NT": NT, "W": W, "prev": {}, "induction": [], "gates": {}}
LAYERS_PREV = list(range(int(os.environ.get("PREV_LAYERS", "12"))))
for L in LAYERS_PREV:
    Qh, Kh, _ = qk_layer(L)
    for layout in ("norm", "neox"):
        r = prev_token_scores(Qh, Kh, layout)
        out["prev"][f"{L}:{layout}"] = r
        best = max(r, key=lambda x: x["att1"])
        log(f"L{L} {layout}: best prev-token head H{best['head']} att1 {best['att1']:.2f} top1 {best['top1']:.2f}; "
            f"heads with att1>0.3: {sum(x['att1'] > 0.3 for x in r)}")
json.dump(out, open(OUT, "w"))

# pick the layout with more structure, then the previous-token heads
score = {lay: sum(max(x["att1"] for x in out["prev"][f"{L}:{lay}"]) for L in LAYERS_PREV) for lay in ("norm", "neox")}
layout = max(score, key=score.get)
prev = sorted([(x["att1"], L, x["head"]) for L in LAYERS_PREV for x in out["prev"][f"{L}:{layout}"]], reverse=True)
prev = [p for p in prev if p[0] > 0.25][:int(os.environ.get("NPREV", "6"))]
out["layout"] = layout; out["layout_score"] = score; out["prev_heads"] = prev
log("layout", layout, score, "prev heads", prev)
json.dump(out, open(OUT, "w"))

# ---- step 2: K-composition induction scores
# P's write for key token t': post_norm(W_O,P W_V,P (an_P * rms(e_t'))) (single head, RMS-normalised, times post-norm weight)
Pw = {}
for _, L, h in prev:
    an = tensor(GLIM, f"blk.{L}.attn_norm.weight"); Wv = tensor(GLIM, f"blk.{L}.attn_v.weight"); Wo = tensor(GLIM, f"blk.{L}.attn_output.weight")
    post = tensor(GLIM, f"blk.{L}.post_attention_norm.weight")
    kv = h // (NH // NKV)
    V = (En * an) @ Wv[kv * DH:(kv + 1) * DH].T          # (NT, DH)
    O = V @ Wo[:, h * DH:(h + 1) * DH].T                  # (NT, D)
    Pw[(L, h)] = rms(O) * post
    del Wv, Wo
log("prev-head writes ready", list(Pw))
Lmin = min(L for _, L, _ in prev) + 1 if prev else 1
for L in range(Lmin, NL):
    an = tensor(GLIM, f"blk.{L}.attn_norm.weight")
    Wq = tensor(GLIM, f"blk.{L}.attn_q.weight"); Wk = tensor(GLIM, f"blk.{L}.attn_k.weight")
    qn = tensor(GLIM, f"blk.{L}.attn_q_norm.weight"); kn = tensor(GLIM, f"blk.{L}.attn_k_norm.weight")
    Qh = headnorm(((En * an) @ Wq.T).reshape(NT, NH, DH), qn)
    for (PL, Ph), Wp in Pw.items():
        if PL >= L:
            continue
        # key side: residual = token + P's write; use the write alone (the token part is the same for every t')
        Kp = ((rms(Wp) * an) @ Wk.T).reshape(NT, NKV, DH)
        Kp = headnorm(Kp, kn)
        for h in range(NH):
            kv = h // (NH // NKV)
            S = Qh[:, h] @ Kp[:, kv].T                   # (NT query tokens, NT previous tokens); offset-0 rotation
            dg = np.diag(S)
            rank = (S > dg[:, None]).sum(1)
            z = (dg - S.mean(1)) / (S.std(1) + 1e-9)
            out["induction"].append({"layer": L, "head": h, "prev": [PL, Ph], "rank_med": float(np.median(rank)),
                                     "top1": float((rank == 0).mean()), "z": float(z.mean())})
    best = max((x for x in out["induction"] if x["layer"] == L), key=lambda x: x["z"])
    log(f"L{L}: best K-composition H{best['head']} with P{best['prev']} z {best['z']:.2f} top1 {best['top1']:.2f} rank_med {best['rank_med']:.0f}")
    del Wq, Wk
    if L % 4 == 3:
        json.dump(out, open(OUT, "w"))
json.dump(out, open(OUT, "w"))

# ---- step 3: output gates of the relation heads, read through task words
cues = ["opposite", "antonym", "reverse", "contrary", "plural", "singular", "past", "tense", "yesterday", "ago", "capital",
        "language", "next", "after", "previous", "before", "upper", "uppercase", "capital", "country", "ing", "now",
        "meaning", "synonym", "similar", "same", "copy", "repeat", "the", "and", "of", ":", "->", "=", "→"]
import json as _j
gv = _j.load(open("/home/trevor/Projects/Research/nonneural-lm/mechanisms-deep/cache/vocab_glimmer.json"))
gidx = {s: i for i, s in enumerate(gv)}
cue_ids = [(c, gidx.get("Ġ" + c, gidx.get(c))) for c in cues]
cue_ids = [(c, i) for c, i in cue_ids if i is not None]
Ec = tensor(GLIM, "token_embd.weight", rows=np.array(sorted(i for _, i in cue_ids)))
order = {i: k for k, i in enumerate(sorted(i for _, i in cue_ids))}
Ec = rms(Ec[[order[i] for _, i in cue_ids]])
for name, (L, h) in {"antonym L44H16": (44, 16), "plural L51H27": (51, 27), "past L47H9": (47, 9), "capital L40H27": (40, 27),
                     "ing L51H19": (51, 19), "capitalise L51H18": (51, 18)}.items():
    an = tensor(GLIM, f"blk.{L}.attn_norm.weight"); Wg = tensor(GLIM, f"blk.{L}.attn_gate.weight")[h * DH:(h + 1) * DH]
    gall = 1 / (1 + np.exp(-((En * an) @ Wg.T)))          # (NT, DH)
    gc = 1 / (1 + np.exp(-((Ec * an) @ Wg.T)))
    base = gall.mean(1)
    zc = (gc.mean(1) - base.mean()) / (base.std() + 1e-9)
    top = np.argsort(-base)[:12]
    out["gates"][name] = {"cue_z": {c: round(float(z), 2) for (c, _), z in zip(cue_ids, zc)},
                          "top_tokens": [(toks[i], round(float(base[i]), 3)) for i in top],
                          "mean_gate": float(base.mean())}
    log(name, "top cue z:", sorted(out["gates"][name]["cue_z"].items(), key=lambda t: -t[1])[:6])
json.dump(out, open(OUT, "w"))
log("done")
