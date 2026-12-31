"""The timestep side of LTX-2.5 as a table. The distilled sampler uses 8 fixed sigmas, so every AdaLN network
(6 timestep MLPs) collapses to 8 rows. Combined with each block's static scale_shift tables this gives, per block and
step, the actual modulation: input scale (1+scale) and the output gates of every sublayer.
Weights only (small MLPs on a scalar input); no transformer forward pass."""
import sys, os, json, math, torch, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import Reader, TX, D, P
SIG = [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875]
r = Reader(TX)

def temb(t, dim=256):
    half = dim // 2
    ex = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / half)
    e = t[:, None] * ex[None]
    e = torch.cat([torch.sin(e), torch.cos(e)], -1)
    return torch.cat([e[:, half:], e[:, :half]], -1)       # flip_sin_to_cos

def adaln(name, t):
    g = lambda k: r.t(P + name + "." + k)
    x = temb(t)
    x = torch.nn.functional.silu(x @ g("emb.timestep_embedder.linear_1.weight").T + g("emb.timestep_embedder.linear_1.bias"))
    x = x @ g("emb.timestep_embedder.linear_2.weight").T + g("emb.timestep_embedder.linear_2.bias")
    return torch.nn.functional.silu(x) @ g("linear.weight").T + g("linear.bias"), x

t = torch.tensor(SIG) * 1000
tabs = {}
for n in ["adaln_single", "audio_adaln_single", "prompt_adaln_single", "audio_prompt_adaln_single",
          "av_ca_video_scale_shift_adaln_single", "av_ca_audio_scale_shift_adaln_single",
          "av_ca_a2v_gate_adaln_single", "av_ca_v2a_gate_adaln_single"]:
    tabs[n], emb = adaln(n, t)
    if n == "adaln_single": vemb = emb
    if n == "audio_adaln_single": aemb = emb
    print(n, tuple(tabs[n].shape), flush=True)
np.savez(f"{D}/adaln_tables.npz", **{k: v.numpy() for k, v in tabs.items()})

V, A = 4096, 2048
names9 = ["shift_msa", "scale_msa", "gate_msa", "shift_mlp", "scale_mlp", "gate_mlp", "shift_q", "scale_q", "gate_q"]
res = []
for b in range(48):
    pre = P + f"transformer_blocks.{b}."
    rec = {"block": b}
    for side, tab, dim, sst in [("v", tabs["adaln_single"], V, "scale_shift_table"), ("a", tabs["audio_adaln_single"], A, "audio_scale_shift_table")]:
        T = r.t(pre + sst)[None] + tab.reshape(8, 9, dim)                      # (8 steps, 9, dim)
        for j, nm in enumerate(names9):
            x = T[:, j]
            if nm.startswith("scale"): x = 1 + x
            rec[f"{side}_{nm}_mean"] = [float(v) for v in x.mean(1)]
            rec[f"{side}_{nm}_absmean"] = [float(v) for v in x.abs().mean(1)]
        pk = r.t(pre + ("prompt_scale_shift_table" if side == "v" else "audio_prompt_scale_shift_table"))[None] + \
            tabs["prompt_adaln_single" if side == "v" else "audio_prompt_adaln_single"].reshape(8, 2, dim)
        rec[f"{side}_kv_shift_absmean"] = [float(v) for v in pk[:, 0].abs().mean(1)]
        rec[f"{side}_kv_scale_mean"] = [float(v) for v in (1 + pk[:, 1]).mean(1)]
    # audio-video cross attention: scale/shift (4 rows: a2v scale, a2v shift, v2a scale, v2a shift) and gate (row 4)
    cv = r.t(pre + "scale_shift_table_a2v_ca_video"); ca = r.t(pre + "scale_shift_table_a2v_ca_audio")
    ssv = cv[None, :4] + tabs["av_ca_video_scale_shift_adaln_single"].reshape(8, 4, V)
    ssa = ca[None, :4] + tabs["av_ca_audio_scale_shift_adaln_single"].reshape(8, 4, A)
    gv = cv[None, 4] + tabs["av_ca_a2v_gate_adaln_single"]      # gate on audio->video output (video width)
    ga = ca[None, 4] + tabs["av_ca_v2a_gate_adaln_single"]      # gate on video->audio output (audio width)
    rec["a2v_gate_absmean"] = [float(v) for v in gv.abs().mean(1)]
    rec["a2v_gate_mean"] = [float(v) for v in gv.mean(1)]
    rec["v2a_gate_absmean"] = [float(v) for v in ga.abs().mean(1)]
    rec["v2a_gate_mean"] = [float(v) for v in ga.mean(1)]
    rec["a2v_vscale_mean"] = [float(v) for v in (1 + ssv[:, 0]).mean(1)]
    rec["v2a_ascale_mean"] = [float(v) for v in (1 + ssa[:, 2]).mean(1)]
    # static per-head gates of the gated attentions (2*sigmoid(bias), the input-independent part)
    for a in ["attn1", "attn2", "audio_attn1", "audio_attn2", "audio_to_video_attn", "video_to_audio_attn"]:
        bb = r.t(pre + a + ".to_gate_logits.bias"); W = r.t(pre + a + ".to_gate_logits.weight")
        rec[f"{a}_gate_bias"] = [float(v) for v in 2 * torch.sigmoid(bb)]
        rec[f"{a}_gate_wnorm"] = float(W.norm(dim=1).mean())
    res.append(rec)
    print(b, "v gate msa/q/mlp", [round(rec[f"v_gate_{n}_absmean"][7], 3) for n in ["msa", "q", "mlp"]],
          "a2v", round(rec["a2v_gate_absmean"][7], 3), "v2a", round(rec["v2a_gate_absmean"][7], 3), flush=True)
json.dump(res, open(f"{D}/adaln_blocks.json", "w"))
print("ADALN_DONE")
