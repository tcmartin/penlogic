"""Where the LTX-2.5 transformer meets the VAEs and the text, from weights only.
1. Video: which of the 128 latent channels the transformer reads (patchify_proj column norms) and writes
   (proj_out row norms), against which channels the video VAE decoder reads (conv_in input energy) and the
   latent statistics stored with the VAE.
2. Audio: the same for the 128 audio latent numbers (8 channels x 16 frequency rows).
3. The text connectors' 128 learnable registers (they pad every prompt to 1024 tokens): size, rank, overlap."""
import sys, os, json, torch, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import Reader, TX, VVAE, AVAE, D, P
t, v, a = Reader(TX), Reader(VVAE), Reader(AVAE)
def sp(x): x = np.asarray(x, np.float64); r = np.argsort(np.argsort(x)); return r
def corr(x, y): return float(np.corrcoef(sp(x), sp(y))[0, 1])
res = {}
# 1. video
rd = t.t(P + "patchify_proj.weight").norm(dim=0).numpy(); wr = t.t(P + "proj_out.weight").norm(dim=1).numpy()
dec = v.t("decoder.conv_in.conv.weight").pow(2).sum((0, 2, 3, 4)).sqrt().numpy()
enc = v.t("encoder.conv_out.conv.weight")[:128].pow(2).sum((1, 2, 3, 4)).sqrt().numpy()
std = v.t("per_channel_statistics.std-of-means").numpy(); mu = v.t("per_channel_statistics.mean-of-means").numpy()
res["video"] = dict(read_vs_write_rank_corr=corr(rd, wr), read_vs_vae_decoder=corr(rd, dec), write_vs_vae_decoder=corr(wr, dec),
                    read_vs_latent_std=corr(rd, std), vae_dec_vs_latent_std=corr(dec, std), read_vs_vae_encoder_out=corr(rd, enc),
                    read_cv=float(rd.std() / rd.mean()), write_cv=float(wr.std() / wr.mean()), dec_cv=float(dec.std() / dec.mean()),
                    latent_std_range=[float(std.min()), float(std.max())])
# effective rank of the in/out projections
for k in ["patchify_proj", "proj_out", "audio_patchify_proj", "audio_proj_out"]:
    s = torch.linalg.svdvals(t.t(P + k + ".weight")); e = s ** 2 / (s ** 2).sum()
    res[k + "_spectrum"] = dict(top1=float(e[0]), top8=float(e[:8].sum()), erank=float(torch.exp(-(e * e.log()).sum())))
# does the output projection undo the input one? cosine of proj_out^T with patchify_proj (pseudo-inverse alignment)
Win, Wout = t.t(P + "patchify_proj.weight"), t.t(P + "proj_out.weight")
M = Wout @ Win          # 128 x 128: what reading-then-writing does with no blocks in between
res["video"]["out_in_product_diag_share"] = float(M.diag().pow(2).sum() / M.pow(2).sum())
# 2. audio
ard = t.t(P + "audio_patchify_proj.weight").norm(dim=0).numpy().reshape(8, 16); awr = t.t(P + "audio_proj_out.weight").norm(dim=1).numpy().reshape(8, 16)
adec = a.t("audio_vae.decoder.conv_in.conv.weight").pow(2).sum((0, 2, 3)).sqrt().numpy()      # per latent channel (8)
astd = a.t("audio_vae.per_channel_statistics.std-of-means").numpy().reshape(8, 16)
res["audio"] = dict(read_by_channel=ard.mean(1).tolist(), read_by_freq_row=ard.mean(0).tolist(), write_by_freq_row=awr.mean(0).tolist(),
                    latent_std_by_freq_row=astd.mean(0).tolist(), vae_decoder_by_channel=adec.tolist(),
                    read_vs_vae_decoder_channel=corr(ard.mean(1), adec), read_vs_latent_std=corr(ard.reshape(-1), astd.reshape(-1)))
# 3. registers
for side in ["video", "audio"]:
    R = t.t(P + f"{side}_embeddings_connector.learnable_registers")
    s = torch.linalg.svdvals(R); e = s ** 2 / (s ** 2).sum(); Rn = R / R.norm(dim=1, keepdim=True); C = Rn @ Rn.T
    res[f"{side}_registers"] = dict(rms=float(R.pow(2).mean().sqrt()), row_norm_mean=float(R.norm(dim=1).mean()), top1=float(e[0]), top8=float(e[:8].sum()),
                                    erank=float(torch.exp(-(e * e.log()).sum())), mean_offdiag_cos=float((C.sum() - C.diag().sum()) / (128 * 127)))
res["keyframes_abs_pos_embedding_norm"] = float(t.t(P + "keyframes_abs_pos_embedding").norm())
json.dump(res, open(f"{D}/tx_io.json", "w"), indent=1); print(json.dumps(res, indent=1))
