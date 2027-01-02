"""Is the Gemma -> LTX text projection structured or noise-like, layer by layer? (weights only)
For each of the 49 Gemma hidden states, the 4096 x 3840 (video) and 2048 x 3840 (audio) block of the projection:
share of its energy in the top 32 singular directions (randomised SVD, two passes over row chunks),
against the share a random Gaussian matrix of the same shape would have."""
import sys, os, json, torch, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import Reader, TE, D
r = Reader(TE); K = 32; out = {}
g = torch.Generator().manual_seed(0)
def top_share(get_rows, o, i, nb):
    Om = torch.randn(nb, i, K + 8, generator=g)
    Y = torch.zeros(nb, o, K + 8); fro = torch.zeros(nb, dtype=torch.float64)
    for a in range(0, o, 256):
        w = get_rows(a, min(o, a + 256)).reshape(-1, nb, i).transpose(0, 1)        # nb x rows x i
        Y[:, a:a + w.shape[1]] = torch.bmm(w, Om); fro += w.pow(2).sum((1, 2)).double()
    Q = torch.linalg.qr(Y)[0]
    B = torch.zeros(nb, K + 8, i)
    for a in range(0, o, 256):
        w = get_rows(a, min(o, a + 256)).reshape(-1, nb, i).transpose(0, 1)
        B += torch.bmm(Q[:, a:a + w.shape[1]].transpose(1, 2), w)
    s = torch.linalg.svdvals(B)[:, :K]
    return ((s.double() ** 2).sum(1) / fro).tolist(), (s[:, 0].double() ** 2 / fro).tolist()
for side, o in [("video", 4096), ("audio", 2048)]:
    k = f"text_embedding_projection.{side}_aggregate_embed.weight"; sl = r.f.get_slice(k)
    share, top1 = top_share(lambda a, b: sl[a:b].float(), o, 3840, 49)
    R = torch.randn(o, 3840, generator=g); s = torch.linalg.svdvals(R); rnd = float((s[:K] ** 2).sum() / (s ** 2).sum())
    out[side] = dict(top32_share_by_layer=share, top1_share_by_layer=top1, random_matrix_top32_share=rnd)
    print(side, "random", round(rnd, 4), "top32 by layer:", " ".join(f"{x:.3f}" for x in share), flush=True)
json.dump(out, open(f"{D}/textproj2.json", "w"), indent=1)
