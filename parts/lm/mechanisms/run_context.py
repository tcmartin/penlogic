"""Measurement 3: loss as a function of available context length, on a fixed set of targets.
Targets: in each of the 64 windows of 1280 tokens, 32 targets spaced every 8 tokens in the last 256.
For context length c, each target is predicted from exactly the c tokens before it."""
import json, sys, numpy as np, torch
from common import *

W = windows()             # 64 x 1280
T = W.shape[1]
tpos = np.arange(T - 256, T, 8)   # 32 target positions per window
cs = [1, 2, 4, 8, 16, 32, 64, 256, 1024]
m = load_model()
Wl = m.lm_head.weight
res, per = {}, {}


@torch.no_grad()
def last_logprob(seqs, tgts, bs):
    lp_all, ok_all, rank_all = [], [], []
    for i in range(0, len(seqs), bs):
        x = torch.as_tensor(seqs[i:i + bs], device="cuda")
        h = m.model(input_ids=x).last_hidden_state[:, -1]
        lg = (h @ Wl.T).float()
        ls = torch.log_softmax(lg, -1)
        t = torch.as_tensor(tgts[i:i + bs], device="cuda")
        lp_all.append(ls.gather(-1, t[:, None])[:, 0].cpu())
        ok_all.append((lg.argmax(-1) == t).cpu())
    return torch.cat(lp_all).numpy(), torch.cat(ok_all).numpy()


for c in cs:
    seqs = np.stack([W[n, p - c:p] for n in range(len(W)) for p in tpos])
    tg = np.array([W[n, p] for n in range(len(W)) for p in tpos])
    bs = max(1, min(512, 16384 // c))
    with Timer(f"c={c} n={len(seqs)}"):
        lp, ok = last_logprob(seqs, tg, bs)
    per[c] = lp
    res[c] = {"loss": float(-lp.mean()), "acc": float(ok.mean())}
    print(c, res[c], flush=True)
np.savez_compressed(OUT + "/context_curve.npz", tpos=tpos, **{f"lp_c{c}": v for c, v in per.items()})
json.dump(res, open(OUT + "/context_curve.json", "w"), indent=1)
