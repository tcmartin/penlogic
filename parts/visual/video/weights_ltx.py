"""What the LTX-2 video VAE weights say, read tensor by tensor from disk (no model is run).
1. Every 3-D convolution: how its weight energy splits over the three time taps, and how much is
   'motion-like' (antisymmetric in time: past minus future) versus 'still' (same at all taps).
2. Which of the 128 latent channels the decoder reads most (decoder.conv_in input energy), and
   which ones it reads in a motion-like way. Checked against the table fitted to data.
3. The encoder's first layer and decoder's last layer as 4x4-pixel patch banks: brightness vs colour."""
import json, numpy as np
from safetensors import safe_open

P = "/media/trevor/ac1a2184-6372-4fc3-914c-df1aa95655bd/trevor/models/LTX-2/vae/diffusion_pytorch_model.safetensors"
D = "/srv/ai/projects/nonneural-visual/vae_ltx2"
f = safe_open(P, "pt")
OPP = np.array([[1, 1, 1], [1, -1, 0], [1, 1, -2]], float); OPP /= np.linalg.norm(OPP, axis=1, keepdims=True)

def time_split(w):
    """w (out, in, 3, kh, kw) -> shares of energy: per tap, still part, motion (odd) part, curvature."""
    w = w.astype(np.float64)
    tot = (w ** 2).sum()
    taps = [(w[:, :, t] ** 2).sum() / tot for t in range(3)]
    mean = w.mean(2, keepdims=True)
    still = (mean ** 2).sum() * 3 / tot
    odd = (((w[:, :, 2] - w[:, :, 0]) / np.sqrt(2)) ** 2).sum() / tot
    return taps, still, odd, 1 - still - odd

if __name__ == "__main__":
    out = {"layers": []}
    for k in f.keys():
        if not k.endswith("weight") or len(f.get_slice(k).get_shape()) != 5:
            continue
        w = f.get_tensor(k).float().numpy()
        if w.shape[2] != 3:
            continue
        taps, still, odd, curv = time_split(w)
        out["layers"].append({"name": k, "shape": list(w.shape), "taps": [round(float(t), 3) for t in taps],
                              "still": round(float(still), 3), "motion_odd": round(float(odd), 3), "curvature": round(float(curv), 3)})
        del w
    for part in ("encoder", "decoder"):
        L = [x for x in out["layers"] if x["name"].startswith(part)]
        wts = np.array([np.prod(x["shape"]) for x in L], float)
        out[f"{part}_weighted_mean"] = {q: round(float(np.average([x[q] for x in L], weights=wts)), 3) for q in ("still", "motion_odd", "curvature")}
        out[f"{part}_most_motion_like"] = sorted(L, key=lambda x: -x["motion_odd"])[:3]
    # 2. latent channels as read by the decoder
    w = f.get_tensor("decoder.conv_in.conv.weight").float().numpy()          # (1024, 128, 3, 3, 3)
    std = f.get_tensor("latents_std").float().numpy()
    e = (w ** 2).sum((0, 2, 3, 4)) * std ** 2                                # energy for typical-size inputs
    order = np.argsort(-e); cum = np.cumsum(e[order]) / e.sum()
    odd_c = (((w[:, :, 2] - w[:, :, 0]) / np.sqrt(2)) ** 2).sum((0, 2, 3)) / (w ** 2).sum((0, 2, 3, 4))
    out["latent_channels_for_50_90_pct_of_decoder_input_energy"] = [int(np.searchsorted(cum, q) + 1) for q in (0.5, 0.9)]
    out["latent_channel_motion_odd_share_quartiles"] = np.round(np.percentile(odd_c, [0, 25, 50, 75, 100]), 3).tolist()
    try:
        W1 = np.load(f"{D}/table_r0_rest.npy")[:128].reshape(128, 8, 32, 32, 3)
        still = W1.mean(1, keepdims=True)
        moving_share = 1 - (still ** 2).sum((1, 2, 3, 4)) * 8 / (W1 ** 2).sum((1, 2, 3, 4))
        out["corr_weight_motion_vs_data_moving_share"] = round(float(np.corrcoef(odd_c, moving_share)[0, 1]), 3)
        de = (W1 ** 2).sum((1, 2, 3, 4)) * std ** 2
        out["corr_weight_energy_vs_data_table_energy_log"] = round(float(np.corrcoef(np.log(e), np.log(de))[0, 1]), 3)
    except FileNotFoundError:
        pass
    # 3. patch banks: encoder input channels are (colour, column, row) of a 4x4 pixel patch
    wi = f.get_tensor("encoder.conv_in.conv.weight").float().numpy()       # (128, 48, 3, 3, 3)
    wo = f.get_tensor("decoder.conv_out.conv.weight").float().numpy()      # (48, 128, 3, 3, 3)
    for name, v in (("encoder_conv_in_input_side", wi.transpose(1, 0, 2, 3, 4).reshape(48, -1)), ("decoder_conv_out_output_side", wo.reshape(48, -1))):
        v = v.reshape(3, 16, -1)
        opp = np.einsum("oc,cpr->opr", OPP, v)
        sh = (opp ** 2).sum((1, 2)) / (opp ** 2).sum()
        out[f"{name}_brightness_rg_by_share"] = np.round(sh, 3).tolist()
    json.dump(out, open("/home/trevor/Projects/Research/nonneural-visual/video/weights_ltx.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "layers"}, indent=0)[:3000])
