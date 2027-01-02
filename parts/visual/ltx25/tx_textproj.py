"""How text enters LTX-2.5, from weights and from the saved text conditionings (no model run).
1. The dual projection reads all 49 Gemma-4 hidden states (embeddings + 48 layers), each RMS-normalised per token,
   concatenated to 188,160 numbers per token. Per-layer weight energy shows which depths feed video and audio.
2. The saved conditionings (outputs of that projection for real prompts) show per-token energy and how much of the
   audio part is predictable from the video part."""
import sys, os, json, glob, torch, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import Reader, TE, D
from safetensors.torch import load_file
r = Reader(TE); out = {}
for side in ["video", "audio"]:
    k = f"text_embedding_projection.{side}_aggregate_embed.weight"
    sl = r.f.get_slice(k); o = sl.get_shape()[0]
    E = torch.zeros(49, dtype=torch.float64); Eo = []
    for a in range(0, o, 256):
        w = sl[a:a + 256].float().reshape(-1, 49, 3840)
        E += (w * w).sum((0, 2)).double()
    out[side + "_layer_energy"] = (E / E.sum()).tolist()
    out[side + "_bias_rms"] = float(r.t(k[:-6] + "bias").pow(2).mean().sqrt())
    print(side, "energy by layer (x100):", " ".join(f"{100*v:.1f}" for v in out[side + "_layer_energy"]), flush=True)
# saved conditionings
C = sorted(set(glob.glob("/home/trevor/Projects/distributed-video-pipeline/vendor/ComfyUI/*put/conditioning/*.safetensors")),
           key=os.path.basename)
seen = {}; conds = []
for p in C:
    b = os.path.basename(p)
    if b in seen: continue
    seen[b] = 1; t = load_file(p)["t000000"][0].float(); conds.append((b, t))
info = []
for b, t in conds:
    v, a = t[:, :4096], t[:, 4096:]
    info.append(dict(name=b, tokens=t.shape[0], v_rms=float(v.pow(2).mean().sqrt()), a_rms=float(a.pow(2).mean().sqrt()),
                     v_tok_norm_cv=float(v.norm(dim=1).std() / v.norm(dim=1).mean())))
out["conditionings"] = info
# is the audio half a linear function of the video half? fit on pooled tokens of half the files, test on the rest
X = [t for _, t in conds]; n = len(X); tr = torch.cat([x for i, x in enumerate(X) if i % 2 == 0]); te = torch.cat([x for i, x in enumerate(X) if i % 2 == 1])
Vtr, Atr, Vte, Ate = tr[:, :4096], tr[:, 4096:], te[:, :4096], te[:, 4096:]
mv, ma = Vtr.mean(0), Atr.mean(0)
A_ = Vtr - mv; G = A_.T @ A_; G += 1e-2 * torch.trace(G) / 4096 * torch.eye(4096)
Wm = torch.linalg.solve(G, A_.T @ (Atr - ma))
pred = (Vte - mv) @ Wm + ma
out["audio_from_video_R2_test"] = float(1 - ((pred - Ate) ** 2).sum() / ((Ate - Ate.mean(0)) ** 2).sum())
out["n_tokens_train_test"] = [tr.shape[0], te.shape[0]]
# token-to-token similarity: how alike are tokens within a prompt (cosine of mean-removed video embeddings)
cs = []
for _, t in conds:
    v = t[:, :4096]; v = v - v.mean(0); v = v / v.norm(dim=1, keepdim=True)
    s = v @ v.T; cs.append(float((s.sum() - s.diag().sum()) / (s.numel() - len(s))))
out["within_prompt_mean_cos_after_centering"] = cs
json.dump(out, open(f"{D}/textproj.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if "energy" not in k}, indent=1)[:3000])
