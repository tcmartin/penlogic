"""Measurement 1: baseline loss / top-1 accuracy of Qwen3.5-0.8B on 64 x 1024 validation tokens.
Saves per-target logprob, argmax, entropy and repeat masks to baseline.npz."""
import json, numpy as np
from common import *

ids = base_windows()
m = load_model()
with Timer("baseline"):
    lp, am, ent = target_logprobs(m, ids, bs=8, want_entropy=True)
masks = repeat_masks(ids)
tgt = ids[:, 1:]
acc = (am == tgt)
np.savez_compressed(OUT + "/baseline.npz", lp=lp, am=am, ent=ent, ids=ids, **masks)

r = {"n_targets": int(lp.size), "loss_nats": float(-lp.mean()), "ppl": float(np.exp(-lp.mean())),
     "top1_acc": float(acc.mean()), "mean_entropy": float(ent.mean())}
# loss by position in window (how much having more context helps, within-window view)
edges = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
pos = np.arange(1, ids.shape[1])
r["by_position"] = []
for a, b in zip(edges[:-1], edges[1:]):
    sel = (pos >= a) & (pos < b)
    r["by_position"].append({"pos_from": a, "pos_to": b, "loss": float(-lp[:, sel].mean()), "acc": float(acc[:, sel].mean())})
# repeat vs non-repeat
for name in ["uni", "big", "tri"]:
    mk = masks[name]
    r[f"{name}_repeat_frac"] = float(mk.mean())
    r[f"{name}_repeat_loss"] = float(-lp[mk].mean()); r[f"{name}_nonrepeat_loss"] = float(-lp[~mk].mean())
    r[f"{name}_repeat_acc"] = float(acc[mk].mean()); r[f"{name}_nonrepeat_acc"] = float(acc[~mk].mean())
big, cok = masks["big"], masks["copy_ok"]
r["big_copy_correct_frac"] = float(cok[big].mean())
r["big_copy_correct_loss"] = float(-lp[big & cok].mean()); r["big_copy_wrong_loss"] = float(-lp[big & ~cok].mean())
r["big_copy_correct_acc"] = float(acc[big & cok].mean()); r["big_copy_wrong_acc"] = float(acc[big & ~cok].mean())
# how often the model's argmax equals the bigram-copy prediction at repeat positions
s = ids
copy_pred = np.full(tgt.shape, -1)
for n in range(len(s)):
    seen = {}
    row = s[n].tolist()
    for p in range(1, len(row)):
        if p >= 2:
            k = (row[p - 2], row[p - 1])
            if k in seen: copy_pred[n, p - 1] = seen[k]
            seen[k] = row[p]
r["big_model_argmax_equals_copy"] = float((am[big] == copy_pred[big]).mean())
json.dump(r, open(OUT + "/baseline.json", "w"), indent=1)
print(json.dumps(r, indent=1))
