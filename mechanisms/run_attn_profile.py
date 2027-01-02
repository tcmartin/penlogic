"""Extra measurements:
(a) Attention profile of each full-attention head on natural text (8 windows of 1024):
    share of attention by distance bucket, duplicate-token score (mass on earlier copies of the
    current token), and natural-text induction score (mass on tokens that followed earlier copies
    of the current token). Only positions whose token occurred earlier count for the last two.
(b) Context-length curve repeated with an <|endoftext|> token prepended, so very short contexts are
    not missing the start-of-document token the model saw in pretraining (same targets as run_context)."""
import json, numpy as np, torch
from common import *

ids = base_windows()[:8]
m = load_model(attn="eager")
LY = layers(m)
cap = {}
hs = [LY[li].self_attn.register_forward_hook(lambda mod, i, o, li=li: cap.__setitem__(li, o[1][0].float())) for li in FULL_LAYERS]
edges = [0, 1, 2, 5, 17, 65, 257, 1025]
prof = {li: np.zeros((8, len(edges) - 1)) for li in FULL_LAYERS}
dup = {li: np.zeros(8) for li in FULL_LAYERS}; ind = {li: np.zeros(8) for li in FULL_LAYERS}
first = {li: np.zeros(8) for li in FULL_LAYERS}
nrep = 0
for w in range(len(ids)):
    x = torch.as_tensor(ids[w:w + 1], device="cuda")
    with torch.no_grad():
        m.model(input_ids=x)
    T = x.shape[1]
    s = x[0]
    same = (s[:, None] == s[None, :]) & torch.ones(T, T, dtype=torch.bool, device="cuda").tril(-1)   # j < i, same token
    nxt = torch.zeros_like(same); nxt[:, 1:] = same[:, :-1]   # position j+1 where x_j == x_i, j+1 <= i
    rep = same.any(1); rep[0] = False
    dist = torch.arange(T, device="cuda")[:, None] - torch.arange(T, device="cuda")[None, :]
    for li in FULL_LAYERS:
        A = cap[li]   # (H, T, T)
        for bi, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
            mk = ((dist >= a) & (dist < b)).float()
            prof[li][:, bi] += ((A * mk).sum(-1)[:, 16:].mean(-1)).cpu().numpy() / len(ids)   # skip first 16 positions
        dup[li] += (A * same).sum(-1)[:, rep].sum(-1).cpu().numpy()
        ind[li] += (A * nxt).sum(-1)[:, rep].sum(-1).cpu().numpy()
        first[li] += A[:, 16:, 0].mean(-1).cpu().numpy() / len(ids)
    nrep += int(rep.sum())
for h in hs: h.remove()
out = {"distance_edges": edges, "profile": {li: prof[li].tolist() for li in FULL_LAYERS},
       "duplicate_token_score": {li: (dup[li] / nrep).tolist() for li in FULL_LAYERS},
       "natural_induction_score": {li: (ind[li] / nrep).tolist() for li in FULL_LAYERS},
       "first_token_score": {li: first[li].tolist() for li in FULL_LAYERS}}
for li in FULL_LAYERS:
    print("L", li, "dup", np.round(out["duplicate_token_score"][li], 2), "nat-ind", np.round(out["natural_induction_score"][li], 2))
    print("   dist profile per head (buckets", edges, ")")
    for h in range(8): print("   H", h, np.round(prof[li][h], 2))
m.set_attn_implementation("sdpa")

# (b) context curve with <|endoftext|> prefix
EOT = 248044
W = windows(); T = W.shape[1]
tpos = np.arange(T - 256, T, 8)
Wl = m.lm_head.weight
res = {}
for c in [1, 2, 4, 8, 16, 32, 64, 256]:
    seqs = np.stack([np.concatenate([[EOT], W[n, p - c:p]]) for n in range(len(W)) for p in tpos])
    tg = torch.as_tensor(np.array([W[n, p] for n in range(len(W)) for p in tpos]), device="cuda")
    bs = max(1, min(512, 16384 // (c + 1)))
    lps, oks = [], []
    with torch.no_grad():
        for i in range(0, len(seqs), bs):
            h = m.model(input_ids=torch.as_tensor(seqs[i:i + bs], device="cuda")).last_hidden_state[:, -1]
            lg = (h @ Wl.T).float(); ls = torch.log_softmax(lg, -1)
            lps.append(ls.gather(-1, tg[i:i + bs, None])[:, 0].cpu()); oks.append((lg.argmax(-1) == tg[i:i + bs]).cpu())
    lp = torch.cat(lps).numpy(); ok = torch.cat(oks).numpy()
    res[c] = {"loss": float(-lp.mean()), "acc": float(ok.mean())}
    print("eot-prefixed c", c, res[c], flush=True)
out["context_curve_eot_prefix"] = res
json.dump(out, open(OUT + "/attn_profile.json", "w"), indent=1)
