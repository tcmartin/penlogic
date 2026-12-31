"""Summarise tx_stats.jsonl into by-depth tables for the map."""
import json, re, sys, numpy as np
D = "/srv/ai/projects/nonneural-visual/ltx25"
rows = [json.loads(l) for l in open(f"{D}/tx_stats.jsonl")]
def fam(k):
    k = k.replace("model.diffusion_model.", "")
    m = re.match(r"transformer_blocks\.(\d+)\.(.+)", k)
    if m: return int(m.group(1)), m.group(2)
    m = re.match(r"(video|audio)_embeddings_connector\.transformer_1d_blocks\.(\d+)\.(.+)", k)
    if m: return f"{m.group(1)}_conn{m.group(2)}", m.group(3)
    return None, k
I8 = [r for r in rows if r["dtype"] == "I8"]
fams = ["attn1.to_q", "attn1.to_k", "attn1.to_v", "attn1.to_out.0", "attn2.to_q", "attn2.to_k", "attn2.to_v", "attn2.to_out.0",
        "ff.net.0.proj", "ff.net.2", "audio_attn1.to_q", "audio_attn1.to_v", "audio_attn2.to_k", "audio_attn2.to_v", "audio_ff.net.0.proj", "audio_ff.net.2",
        "audio_to_video_attn.to_q", "audio_to_video_attn.to_k", "audio_to_video_attn.to_v", "audio_to_video_attn.to_out.0",
        "video_to_audio_attn.to_q", "video_to_audio_attn.to_k", "video_to_audio_attn.to_v", "video_to_audio_attn.to_out.0"]
tab = {}
for r in I8:
    b, f = fam(r["k"]); f = f.replace(".weight", "")
    tab.setdefault(f, {})[b] = r
blocks = sorted({b for f in tab.values() for b in f if isinstance(b, int)})
print("blocks with matrix stats:", blocks)
for stat in ["rms", "stable_rank", "E16", "col_top1pct", "col_max_over_med"]:
    print(f"\n### {stat}")
    print("| matrix | " + " | ".join(str(b) for b in blocks) + " |")
    for f in fams:
        if f not in tab: continue
        vals = [tab[f].get(b, {}).get(stat) for b in blocks]
        print(f"| {f} | " + " | ".join("" if v is None else (f"{v:.3f}" if stat != "stable_rank" else f"{v:.1f}") for v in vals) + " |")
# small tensors per block
small = {}
for r in rows:
    b, f = fam(r["k"])
    if isinstance(b, int) and r["dtype"] != "I8": small.setdefault(f, {})[b] = r
print("\n### norm gains (mean) by block")
for f in ["attn1.q_norm.weight", "attn1.k_norm.weight", "attn2.q_norm.weight", "attn2.k_norm.weight", "audio_to_video_attn.q_norm.weight", "audio_to_video_attn.k_norm.weight", "video_to_audio_attn.k_norm.weight"]:
    if f in small: print(f, [round(small[f][b]["mean"], 2) for b in sorted(small[f])])
print("\n### connectors")
for f in sorted(tab):
    pass
for r in I8:
    b, f = fam(r["k"])
    if isinstance(b, str): print(b, f.replace(".weight", ""), "rms %.4f stable_rank %.1f E16 %.3f col_top1pct %.3f" % (r["rms"], r["stable_rank"], r["E16"], r["col_top1pct"]))
