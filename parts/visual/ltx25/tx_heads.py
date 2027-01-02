"""Per-head sizes of every attention in LTX-2.5 (weights only), at a sample of depths.
For head h: score scale = |g_q * W_q rows of h| * |g_k * W_k rows of h| / sqrt(d) (how sharp its attention can be),
and write scale = |W_v rows of h| * |W_out columns of h| (how much it can write). Row norms ignore the ConvRot rotation;
W_out columns need it undone (done here). Reports how evenly heads share the write energy, per attention and depth."""
import sys, os, json, torch, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import Reader, TX, D, P
r = Reader(TX)
SAMPLE = [0, 2, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 46, 47]
def rown(k):
    t = r.raw(k).float(); s = r.raw(k[:-6] + "weight_scale").float()
    return t.pow(2).sum(1).mul(s.reshape(-1).pow(2)).sqrt()
res = []
for b in SAMPLE:
    rec = {"block": b}
    for a, H in [("attn1", 32), ("attn2", 32), ("audio_attn1", 32), ("audio_attn2", 32), ("audio_to_video_attn", 32), ("video_to_audio_attn", 32)]:
        pre = P + f"transformer_blocks.{b}.{a}."
        gq, gk = r.t(pre + "q_norm.weight"), r.t(pre + "k_norm.weight")
        q = (rown(pre + "to_q.weight") * gq).reshape(H, -1).norm(dim=1); k = (rown(pre + "to_k.weight") * gk).reshape(H, -1).norm(dim=1)
        d = gq.numel() // H
        v = rown(pre + "to_v.weight").reshape(H, -1).norm(dim=1)
        wo = r.t(pre + "to_out.0.weight"); o = wo.pow(2).sum(0).reshape(H, -1).sum(1).sqrt(); del wo
        sc = (q * k / d ** 0.5); wr = v * o; e = wr ** 2 / (wr ** 2).sum()
        srt = torch.sort(e, descending=True)[0]
        rec[a] = dict(score_scale_median=float(sc.median()), score_scale_max=float(sc.max()), write_top4_share=float(srt[:4].sum()),
                      write_heads_for_half=int((srt.cumsum(0) < 0.5).sum() + 1), write_min_over_median=float(wr.min() / wr.median()),
                      qnorm_gain_mean=float(gq.mean()), knorm_gain_mean=float(gk.mean()))
    res.append(rec)
    print(b, {a: (round(rec[a]["score_scale_median"], 2), rec[a]["write_heads_for_half"], round(rec[a]["write_min_over_median"], 2)) for a in rec if a != "block"}, flush=True)
json.dump(res, open(f"{D}/tx_heads.json", "w"), indent=1); print("HEADS_DONE")
