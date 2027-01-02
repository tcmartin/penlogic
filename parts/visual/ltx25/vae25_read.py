"""LTX-2.5 video VAE decoder, read like the LTX-2 one (video/ltx_upsamplers.py, video/weights_ltx.py), weights only.
Upsamplers write sub-voxels: channel index (c, t, y, x) for (2,2,2) steps, (c, t) for the time-only step, (c, y, x)
for the space-only step. For each: share of weight energy common to all sub-voxels, time / row / column differences,
and the cosine between the two time halves. Also: how much of each 3x3x3 kernel sits on each time tap (past, now,
future) and the motion-like share (past minus future), by stage, and the first-conv-of-ResNet rank-one test."""
import sys, os, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from common import Reader, VVAE, D
r = Reader(VVAE); res = {}
for name, k, st in [("up1 (t,h,w)x2 1024->512", "decoder.up_blocks.1.conv.conv.weight", (2, 2, 2)),
                    ("up3 (t,h,w)x2 512->512", "decoder.up_blocks.3.conv.conv.weight", (2, 2, 2)),
                    ("up5 time x2 512->256", "decoder.up_blocks.5.conv.conv.weight", (2, 1, 1)),
                    ("up7 space x2 256->128", "decoder.up_blocks.7.conv.conv.weight", (1, 2, 2))]:
    W = r.get(k).astype(np.float64); n = int(np.prod(st)); C = W.shape[0] // n
    W = W.reshape((C,) + st + (-1,)); tot = (W ** 2).sum()
    mean = W.mean((1, 2, 3), keepdims=True); row = {"out_channels": C, "shared_by_all": float((mean ** 2).sum() * n / tot)}
    for nm, ax in (("time_difference", 1), ("row_difference", 2), ("column_difference", 3)):
        if st[ax - 1] == 1: continue
        d = W.mean(tuple(a for a in (1, 2, 3) if a != ax), keepdims=True)
        diff = np.take(d, 1, axis=ax) - np.take(d, 0, axis=ax)
        row[nm] = float((diff ** 2).sum() * n / 4 / tot)
    row["interactions_rest"] = 1 - sum(v for kk, v in row.items() if kk not in ("out_channels",))
    if st[0] == 2:
        t0 = W[:, 0].reshape(C, -1); t1 = W[:, 1].reshape(C, -1)
        cos = (t0 * t1).sum(1) / (np.linalg.norm(t0, axis=1) * np.linalg.norm(t1, axis=1) + 1e-12)
        row["time_halves_cosine_p10_p50_p90"] = np.round(np.percentile(cos, [10, 50, 90]), 3).tolist()
    res[name] = row; print(name, json.dumps(row), flush=True); del W
# time taps of every 3-D conv, by stage
stage = {}
for k in sorted(r.keys):
    if not k.endswith("conv.weight") or r.f.get_slice(k).get_shape()[2] != 3: continue
    W = r.get(k).astype(np.float64); e = (W ** 2).sum((0, 1, 3, 4)); m = ((W[:, :, 0] - W[:, :, 2]) ** 2).sum() / 2 / (W ** 2).sum()
    s = ".".join(k.split(".")[:2]) if "blocks" not in k else ".".join(k.split(".")[:3])
    stage.setdefault(s, []).append([float(x) for x in e / e.sum()] + [float(m)])
res["time_taps_by_stage"] = {s: {"past_now_future": np.round(np.mean([v[:3] for v in L], 0), 3).tolist(), "motion_like": round(float(np.mean([v[3] for v in L])), 3), "convs": len(L)} for s, L in stage.items()}
for s, v in res["time_taps_by_stage"].items(): print(s, v, flush=True)
# rank-one test on the first conv of each decoder ResNet (LTX-2: 77-87% in one direction in the middle block)
ro = {}
for k in sorted(r.keys):
    if k.startswith("decoder.up_blocks") and k.endswith("conv1.conv.weight"):
        W = r.t(k); W2 = W.reshape(W.shape[0], -1)
        s = torch.linalg.svdvals(W2 @ W2.T if W2.shape[0] <= W2.shape[1] else W2.T @ W2)
        ro[k.replace("decoder.up_blocks.", "").replace(".conv.weight", "")] = round(float(s[0] / s.sum()), 3)
res["resnet_conv1_top_direction_share"] = ro; print(ro)
json.dump(res, open(f"{D}/vae25_read.json", "w"), indent=1)
