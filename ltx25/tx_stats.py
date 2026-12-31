"""Whole-model statistics of the LTX-2.5 22B transformer, one tensor at a time (no forward pass).
int8 matrices: RMS, spectrum (randomised SVD, k=64), stable rank, input-column concentration (after undoing the
ConvRot rotation). Small tensors (norm weights, gates, AdaLN tables, biases): summary numbers.
Appends JSON lines to $D/tx_stats.jsonl and resumes from it."""
import sys, os, json, time, re, torch, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import Reader, TX, D, header

out = f"{D}/tx_stats.jsonl"
done = set()
if os.path.exists(out):
    for l in open(out):
        done.add(json.loads(l)["k"])
r = Reader(TX); h = header(TX)
def natkey(s): return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]
keys = sorted([k for k in h if not k.endswith(("comfy_quant", "weight_scale"))], key=natkey)
# the machine is shared: big int8 matrices only for a sample of depths; small tensors for every block
SAMPLE = {0, 1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 46, 47}
def wanted(k):
    m = re.search(r"transformer_blocks\.(\d+)\.", k)
    return not (m and h[k]["dtype"] == "I8" and "embeddings_connector" not in k and int(m.group(1)) not in SAMPLE)
keys = [k for k in keys if wanted(k)]
g = torch.Generator().manual_seed(0)
fo = open(out, "a")
for k in keys:
    if k in done: continue
    t0 = time.time(); rec = {"k": k, "shape": h[k]["shape"], "dtype": h[k]["dtype"]}
    if h[k]["dtype"] == "I8":
        w = r.t(k, unrotate=False)
        o, i = w.shape
        fro2 = float((w * w).sum()); rec["rms"] = (fro2 / w.numel()) ** 0.5
        kk = 16   # cheap randomised spectrum: the singular values do not depend on the ConvRot rotation
        wr = r.t(k, unrotate=False)
        Om = torch.randn(i, kk + 8, generator=g)
        Y = wr @ Om
        Y = wr @ (wr.T @ torch.linalg.qr(Y)[0])
        Q = torch.linalg.qr(Y)[0]
        s = torch.linalg.svdvals(Q.T @ wr)[:kk]
        e = (s ** 2).double() / fro2
        rec["sv_top"] = [float(x) for x in s[:8]]
        rec["E1"], rec["E8"], rec["E16"] = float(e[0]), float(e[:8].sum()), float(e[:16].sum())
        rec["stable_rank"] = fro2 / float(s[0]) ** 2
        # input-column energy in the original basis, from 512 sampled rows (rotation undone on those rows only)
        rows = torch.randperm(o, generator=g)[:512]
        from common import hadamard
        ws = (wr[rows].reshape(len(rows), i // 256, 256) @ hadamard(256).T).reshape(len(rows), i)
        col = (ws * ws).sum(0); row = (wr * wr).sum(1)
        cs = torch.sort(col, descending=True)[0]; rs = torch.sort(row, descending=True)[0]
        rec["col_top1pct"] = float(cs[: max(1, i // 100)].sum() / col.sum())
        rec["row_top1pct"] = float(rs[: max(1, o // 100)].sum() / row.sum())
        rec["col_top_idx"] = [int(x) for x in torch.argsort(col, descending=True)[:8]]
        rec["col_max_over_med"] = float(cs[0] / cs[i // 2])
    else:
        w = r.t(k).reshape(-1) if len(h[k]["shape"]) <= 1 else r.t(k)
        x = w.reshape(-1)
        rec.update(mean=float(x.mean()), std=float(x.std()) if x.numel() > 1 else 0.0, rms=float((x * x).mean().sqrt()),
                   min=float(x.min()), max=float(x.max()), absmax_idx=int(x.abs().argmax()))
        if w.dim() == 2 and w.shape[0] <= 9:   # AdaLN tables: per-row summary
            rec["rows"] = [[float(v.mean()), float(v.std()), float(v.abs().max())] for v in w]
        if w.dim() == 2 and min(w.shape) > 9 and w.numel() < 5e8:
            s = torch.linalg.svdvals(w.float()) if max(w.shape) <= 8192 else None
            if s is not None:
                e = s ** 2 / (s ** 2).sum(); rec["E1"] = float(e[0]); rec["E8"] = float(e[:8].sum())
                rec["stable_rank"] = float((s ** 2).sum() / s[0] ** 2)
    rec["sec"] = round(time.time() - t0, 2)
    fo.write(json.dumps(rec) + "\n"); fo.flush()
print("TX_STATS_DONE")
