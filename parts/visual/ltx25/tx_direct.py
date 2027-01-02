"""How directly does each sublayer write into the final latent prediction? (weights only)
For a sublayer's output matrix W (rows = residual-stream dims), the share of its energy inside the 128-dim subspace
that the final output projection reads (proj_out rows for video, audio_proj_out rows for audio). A random matrix
would put 128/4096 = 3.1% (video) or 128/2048 = 6.25% (audio) there. Row space only, so the ConvRot rotation
(which acts on columns) does not matter."""
import sys, os, json, torch, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import Reader, TX, D, P
r = Reader(TX)
Qv = torch.linalg.qr(r.t(P + "proj_out.weight").T)[0]          # 4096 x 128
Qa = torch.linalg.qr(r.t(P + "audio_proj_out.weight").T)[0]    # 2048 x 128
Pv_in = torch.linalg.qr(r.t(P + "patchify_proj.weight"))[0]    # 4096 x 128: where the latent enters the stream
SAMPLE = [0, 2, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 46, 47]
res = {"random_video": 128 / 4096, "random_audio": 128 / 2048, "patchify_in_vs_proj_out_overlap": float((Qv.T @ Pv_in).pow(2).sum() / 128), "blocks": []}
print("overlap of the latent's entry and exit subspaces:", round(res["patchify_in_vs_proj_out_overlap"], 3), flush=True)
for b in SAMPLE:
    rec = {"block": b}
    for name, k, Q in [("video_self", "attn1.to_out.0", Qv), ("video_text", "attn2.to_out.0", Qv), ("audio_to_video", "audio_to_video_attn.to_out.0", Qv), ("video_ff", "ff.net.2", Qv),
                       ("audio_self", "audio_attn1.to_out.0", Qa), ("audio_text", "audio_attn2.to_out.0", Qa), ("video_to_audio", "video_to_audio_attn.to_out.0", Qa), ("audio_ff", "audio_ff.net.2", Qa)]:
        W = r.t(P + f"transformer_blocks.{b}.{k}.weight", unrotate=False)
        rec[name] = float((Q.T @ W).pow(2).sum() / W.pow(2).sum())
    res["blocks"].append(rec); print(b, {k: round(v, 3) for k, v in rec.items() if k != "block"}, flush=True)
json.dump(res, open(f"{D}/tx_direct.json", "w"), indent=1)
