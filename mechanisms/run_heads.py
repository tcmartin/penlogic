"""Measurement 2: induction and previous-token heads in the 6 full-attention layers, plus ablations.

Part A (synthetic): 32 sequences of 128 random tokens repeated twice (256 tokens; tokens sampled from
the set of tokens seen in validation text). For every full-attention head:
  induction score = mean attention from position i in the 2nd copy to position i-128+1
  prev-token score = mean attention from i to i-1 (on natural text windows)
  also: model loss on the 2nd copy (in-context copying ability).
Part B (ablation): mean-ablate a head (replace its pre-o_proj output slice with its mean over natural
text) and measure loss change on natural text, split by repeat/non-repeat target positions, and on
the synthetic 2nd copy. Also mean-ablate each whole token mixer (attention or DeltaNet) and each MLP.
"""
import json, sys, numpy as np, torch
from common import *

torch.manual_seed(0)
rng = np.random.default_rng(0)
ids_nat = base_windows()                 # 64 x 1024
vocab_seen = np.unique(val_tokens())
L, NS = 128, 32
first = rng.choice(vocab_seen, size=(NS, L))
syn = np.concatenate([first, first], 1).astype(np.int64)

m = load_model(attn="eager")
LY = layers(m)
NH, HD = 8, 256

# ---------- attention capture ----------
captured = {}
def cap_hook(li):
    def f(mod, inp, out):
        captured[li] = out[1].float().mean(0).cpu() if out[1] is not None else None   # (H, T, T) batch-mean
    return f

hs = [LY[li].self_attn.register_forward_hook(cap_hook(li)) for li in FULL_LAYERS]
with torch.no_grad():
    m.model(input_ids=torch.as_tensor(syn, device="cuda"))
ind_score, prev_syn = {}, {}
for li in FULL_LAYERS:
    A = captured[li]
    i = torch.arange(L + 1, 2 * L)
    ind_score[li] = A[:, i, i - L + 1].mean(-1).numpy()
    j = torch.arange(1, 2 * L)
    prev_syn[li] = A[:, j, j - 1].mean(-1).numpy()
# previous-token score on natural text (8 windows)
prev_nat = {li: np.zeros(NH) for li in FULL_LAYERS}
first_tok = {li: np.zeros(NH) for li in FULL_LAYERS}
self_tok = {li: np.zeros(NH) for li in FULL_LAYERS}
for w in range(8):
    with torch.no_grad():
        m.model(input_ids=torch.as_tensor(ids_nat[w:w + 1], device="cuda"))
    for li in FULL_LAYERS:
        A = captured[li]; T = A.shape[-1]; j = torch.arange(1, T)
        prev_nat[li] += A[:, j, j - 1].mean(-1).numpy() / 8
        first_tok[li] += A[:, 1:, 0].mean(-1).numpy() / 8
        self_tok[li] += A[:, j, j].mean(-1).numpy() / 8
for h in hs: h.remove()
captured.clear()
# switch back to fast attention for the ablation runs
m.set_attn_implementation("sdpa")

# ---------- means for ablation (natural text, 16 windows) ----------
sums, cnt = {}, 0
def mean_hook(key):
    def f(mod, args):
        x = args[0].float()
        sums[key] = sums.get(key, 0) + x.sum((0, 1))
    return f
def mean_out_hook(key):
    def f(mod, inp, out):
        o = out[0] if isinstance(out, tuple) else out
        sums[key] = sums.get(key, 0) + o.float().sum((0, 1))
    return f
hs = []
for li, lay in enumerate(LY):
    if li in FULL_LAYERS:
        hs.append(lay.self_attn.o_proj.register_forward_pre_hook(mean_hook(("heads", li))))
        hs.append(lay.self_attn.register_forward_hook(mean_out_hook(("mixer", li))))
    else:
        hs.append(lay.linear_attn.register_forward_hook(mean_out_hook(("mixer", li))))
    hs.append(lay.mlp.register_forward_hook(mean_out_hook(("mlp", li))))
with torch.no_grad():
    for w in range(0, 16, 4):
        m.model(input_ids=torch.as_tensor(ids_nat[w:w + 4], device="cuda"))
for h in hs: h.remove()
ntok = 16 * ids_nat.shape[1]
means = {k: (v / ntok).to(torch.bfloat16) for k, v in sums.items()}

# ---------- ablation machinery ----------
def head_ablate_hook(li, heads):
    mu = means[("heads", li)]
    def f(mod, args):
        x = args[0].clone()
        for h in heads:
            x[..., h * HD:(h + 1) * HD] = mu[h * HD:(h + 1) * HD]
        return (x,)
    return f
def out_ablate_hook(key):
    mu = means[key]
    def f(mod, inp, out):
        if isinstance(out, tuple):
            return (torch.zeros_like(out[0]) + mu,) + tuple(out[1:])
        return torch.zeros_like(out) + mu
    return f

def install(spec):
    """spec: list of ("head", li, [heads]) / ("mixer", li) / ("mlp", li)"""
    hs = []
    for s in spec:
        if s[0] == "head":
            hs.append(LY[s[1]].self_attn.o_proj.register_forward_pre_hook(head_ablate_hook(s[1], s[2])))
        elif s[0] == "mixer":
            mod = LY[s[1]].self_attn if s[1] in FULL_LAYERS else LY[s[1]].linear_attn
            hs.append(mod.register_forward_hook(out_ablate_hook(("mixer", s[1]))))
        elif s[0] == "mlp":
            hs.append(LY[s[1]].mlp.register_forward_hook(out_ablate_hook(("mlp", s[1]))))
    return hs

base = np.load(OUT + "/baseline.npz")
masks = {k: base[k] for k in ["big", "tri", "copy_ok"]}

def evaluate(spec, nwin):
    hs = install(spec)
    try:
        lp, am = target_logprobs(m, ids_nat[:nwin], bs=8)
        slp, _ = target_logprobs(m, syn, bs=32, want_argmax=False)
    finally:
        for h in hs: h.remove()
    big = masks["big"][:nwin]; tri = masks["tri"][:nwin]; cok = masks["copy_ok"][:nwin]
    tgt = ids_nat[:nwin, 1:]
    return {"loss": float(-lp.mean()), "acc": float((am == tgt).mean()),
            "loss_bigram_repeat": float(-lp[big].mean()), "loss_nonrepeat": float(-lp[~big].mean()),
            "loss_trigram_repeat": float(-lp[tri].mean()),
            "loss_copy_correct": float(-lp[big & cok].mean()),
            "acc_copy_correct": float((am == tgt)[big & cok].mean()),
            "syn_2nd_copy_loss": float(-slp[:, L:].mean()), "syn_1st_copy_loss": float(-slp[:, :L - 1].mean())}

results = {"induction_score": {li: ind_score[li].tolist() for li in FULL_LAYERS},
           "prev_token_score_synthetic": {li: prev_syn[li].tolist() for li in FULL_LAYERS},
           "prev_token_score_natural": {li: prev_nat[li].tolist() for li in FULL_LAYERS},
           "first_token_score_natural": {li: first_tok[li].tolist() for li in FULL_LAYERS},
           "self_token_score_natural": {li: self_tok[li].tolist() for li in FULL_LAYERS}}
NW = 32
with Timer("clean"):
    results["clean_32"] = evaluate([], NW)
    results["clean_64"] = evaluate([], 64)
print("clean", results["clean_32"], flush=True)

allheads = sorted([(float(ind_score[li][h]), li, h) for li in FULL_LAYERS for h in range(NH)], reverse=True)
PART = sys.argv[1] if len(sys.argv) > 1 else "heads"
if PART == "heads":
    results["single_head"] = {}
    with Timer("single heads"):
        for sc, li, h in allheads:
            r = evaluate([("head", li, [h])], NW)
            results["single_head"][f"L{li}H{h}"] = {"induction": sc, **r}
            print(f"L{li}H{h} ind={sc:.3f}", {k: round(v - results['clean_32'][k], 4) for k, v in r.items()}, flush=True)
    results["top_k_induction"] = {}
    with Timer("top-k"):
        for k in [1, 2, 4, 8, 16, 48]:
            spec = {}
            for sc, li, h in allheads[:k]:
                spec.setdefault(li, []).append(h)
            r = evaluate([("head", li, hs_) for li, hs_ in spec.items()], 64)
            results["top_k_induction"][k] = {"heads": [f"L{li}H{h}" for _, li, h in allheads[:k]], **r}
            print("top", k, r, flush=True)
    json.dump(results, open(OUT + "/heads.json", "w"), indent=1)
else:
    results = {"clean_32": results["clean_32"], "mixer": {}, "mlp": {}}
    with Timer("layers"):
        for li in range(len(LY)):
            results["mixer"][li] = evaluate([("mixer", li)], NW)
            results["mlp"][li] = evaluate([("mlp", li)], NW)
            print(li, "mixer", round(results["mixer"][li]["loss"], 3), "rep", round(results["mixer"][li]["loss_bigram_repeat"], 3),
                  "syn2", round(results["mixer"][li]["syn_2nd_copy_loss"], 3), "| mlp", round(results["mlp"][li]["loss"], 3), flush=True)
        results["all_attention_mixers"] = evaluate([("mixer", li) for li in FULL_LAYERS], NW)
    json.dump(results, open(OUT + "/layers.json", "w"), indent=1)
print("saved")
