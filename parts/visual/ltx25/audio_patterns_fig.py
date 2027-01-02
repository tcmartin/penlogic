"""Figure: what each of the 8 audio latent channels paints into the log-mel (centre frequency row 8),
from the weights alone (straight-through path) and from the data-fitted linear table (3 causal taps)."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = "/srv/ai/projects/nonneural-visual/ltx25"
P = np.load(f"{D}/audio_weight_patterns.npy")[:, 0]           # (8, 33, 64)
W = np.load(f"{D}/audio_table_linear.npy")                    # (3*128+1, 4*64*2), taps [2,1,0]
fig, ax = plt.subplots(2, 8, figsize=(16, 5))
for c in range(8):
    a = P[c, 13:29]; m = np.abs(a).max(); ax[0, c].imshow(a.T, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-m, vmax=m)
    ax[0, c].set_title(f"ch {c} weights"); 
    resp = []
    for d in (0, 1, 2):                                       # the latent at t0 is tap d for output latent t0+d
        tap = 2 - d                                           # feature block order: taps [2,1,0] -> block index of tap 0 is 2
        row = W[128 * (2 - d) + c * 16 + 8]                   # input (tap d, channel c, freq row 8)
        resp.append(row.reshape(4, 64, 2)[:, :, 0])
    resp = np.concatenate(resp, 0); m = np.abs(resp).max()
    ax[1, c].imshow(resp.T, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-m, vmax=m); ax[1, c].set_title(f"ch {c} data table")
for a in ax.ravel(): a.set_xticks([]); a.set_yticks([])
ax[0, 0].set_ylabel("mel band"); ax[1, 0].set_ylabel("mel band"); ax[1, 0].set_xlabel("time (10 ms frames)")
plt.tight_layout(); plt.savefig("/home/trevor/Projects/Research/nonneural-visual/ltx25/audio_patterns.png", dpi=80)
