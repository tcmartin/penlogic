"""Audio-video cross-attention in LTX-2.5, read from weights. Both directions use RoPE on time only (seconds,
token middles), split layout: in each of 32 heads (64 dims) dim d pairs with d+32 and rotates at its own frequency;
head h owns frequencies 32h..32h+31 of a geometric ladder from 1 to 10000 (x pi/2, then /10 per second).
So each head has a fixed temporal scale. Per head and frequency pair we take the weight energy that can reach the
score (q-norm gain x row norm of W_q, times the same for k; row norms do not depend on the ConvRot rotation),
and build the head's time kernel K(dt) = sum_f A_f cos(w_f dt): the best-case (phase-aligned) dependence of the
score on the time gap. Also the bias-only kernel (the content-free part of q and k).
No forward pass."""
import sys, os, json, math, torch, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import Reader, TX, D, P
r = Reader(TX)
idx = torch.arange(1024, dtype=torch.float64)
w = (10000.0 ** (idx / 1023) * math.pi / 2 / 10).reshape(32, 32)        # rad per second, head x pair
dts = torch.linspace(-3, 3, 1201, dtype=torch.float64)
def rownorm(k):
    t = r.raw(k).float(); s = r.raw(k[:-6] + "weight_scale").float()
    return (t.pow(2).sum(1, keepdim=True).sqrt() * s.abs()).reshape(-1)
res = []
for b in range(48):
    rec = {"block": b}
    for a in ["audio_to_video_attn", "video_to_audio_attn"]:
        pre = P + f"transformer_blocks.{b}.{a}."
        gq, gk = r.t(pre + "q_norm.weight"), r.t(pre + "k_norm.weight")
        nq, nk = rownorm(pre + "to_q.weight"), rownorm(pre + "to_k.weight")
        bq, bk = r.t(pre + "to_q.bias") * gq, r.t(pre + "to_k.bias") * gk
        eq = (gq * nq).reshape(32, 2, 32).pow(2).sum(1).sqrt()            # head x pair
        ek = (gk * nk).reshape(32, 2, 32).pow(2).sum(1).sqrt()
        A = (eq * ek).double()                                            # pair amplitude
        K = (A[:, :, None] * torch.cos(w[:, :, None] * dts[None, None])).sum(1)   # head x dt
        Kn = K / K[:, 600:601]
        half = []
        for h in range(32):
            above = (Kn[h, 600:] >= 0.5).int(); j = int(torch.argmin(above)) if (above == 0).any() else 600
            half.append(float(dts[600 + j]))
        # bias-only kernel: q_bias rotated by w*dt dotted with k_bias, per pair
        bqh, bkh = bq.reshape(32, 2, 32).double(), bk.reshape(32, 2, 32).double()
        dot = (bqh * bkh).sum(1); crs = bqh[:, 0] * bkh[:, 1] - bqh[:, 1] * bkh[:, 0]
        Kb = (dot[:, :, None] * torch.cos(w[:, :, None] * dts[None, None]) + crs[:, :, None] * torch.sin(w[:, :, None] * dts[None, None])).sum(1)
        peak = dts[Kb.argmax(1)]
        hs = A.sum(1)
        rec[a] = dict(head_energy=[float(x) for x in hs / hs.sum()], half_width_s=half,
                      bias_kernel_peak_s=[float(x) for x in peak], bias_kernel_range=[float(x) for x in (Kb.max(1).values - Kb.min(1).values)],
                      out_rms=float(r.t(pre + "to_out.0.weight", unrotate=False).pow(2).mean().sqrt()),
                      v_rms=float(r.t(pre + "to_v.weight", unrotate=False).pow(2).mean().sqrt()),
                      gate_static=[float(x) for x in 2 * torch.sigmoid(r.t(pre + "to_gate_logits.bias"))])
    res.append(rec)
    for a in ["audio_to_video_attn", "video_to_audio_attn"]:
        he = np.array(rec[a]["head_energy"]); hw = np.array(rec[a]["half_width_s"])
        print(b, a[:5], "energy-weighted half-width %.3fs" % float((he * hw).sum()), "share of energy in heads 0-7 / 8-15 / 16-23 / 24-31:",
              [round(float(he[i:i + 8].sum()), 3) for i in range(0, 32, 8)], flush=True)
json.dump({"freq_rad_per_s": w.tolist(), "blocks": res}, open(f"{D}/avcross.json", "w"))
print("AVCROSS_DONE")
