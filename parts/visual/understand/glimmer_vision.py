"""Muse Glimmer 1.5 vision encoder, read from its GGUF (one tensor at a time, CPU only).
1. Position table (1024 positions = 32x32 grid, 1536 wide): how much of it is smooth 2-D waves
   over the grid (low-frequency 2-D cosine transform), i.e. how few numbers describe it.
2. Projector into the language model: mm.0 takes a 2x2 group of patches (4 x 1536 inputs).
   Does it treat the four positions the same (plain pooling) or differently (keeps where in the
   2x2 group a feature was)? And how many directions do mm.0 / mm.2 really use (singular values)?"""
import json, numpy as np, torch, gguf
from scipy.fft import dct

r = gguf.GGUFReader("/srv/ai/models/muse-glimmer-1.5-30b/mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")
T = {t.name: t for t in r.tensors}
def get(name):
    t = T[name]
    if t.tensor_type.name in ("F32", "F16"):
        return np.array(t.data, dtype=np.float32)
    if t.tensor_type.name == "BF16":
        raw = np.array(t.data).view(np.uint16).astype(np.uint32) << 16
        return raw.view(np.float32).reshape(tuple(int(x) for x in reversed(t.shape)))
    return gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float32)

out = {}
pos = get("v.position_embd.weight")                     # (1024, 1536)
g = int(np.sqrt(pos.shape[0]))
P = pos.reshape(g, g, -1)
C = dct(dct(P, norm="ortho", axis=0), norm="ortho", axis=1)   # 2-D cosine transform over the grid
E = (C ** 2).sum(-1)
tot = E.sum()
u = np.arange(g); rad = np.maximum(u[:, None], u[None])
out["position_grid"] = g
out["position_energy_in_lowest_kxk_waves"] = {str(k): round(float(E[:k, :k].sum() / tot), 3) for k in (1, 2, 4, 8, 16)}
s = np.linalg.svd(pos - pos.mean(0), compute_uv=False) ** 2
out["position_rank_for_90_99pct"] = [int(np.searchsorted(np.cumsum(s) / s.sum(), q) + 1) for q in (0.9, 0.99)]
out["position_mean_vector_share"] = round(float((pos.mean(0) ** 2).sum() * len(pos) / (pos ** 2).sum()), 3)
# similarity of neighbours vs distance: does the table encode distance smoothly?
pn = pos / np.linalg.norm(pos, axis=1, keepdims=True)
S = (pn @ pn.T).reshape(g, g, g, g)
dist_sim = {}
for d in (1, 2, 4, 8, 16):
    dist_sim[str(d)] = round(float(np.mean([S[i, j, i + d, j] for i in range(g - d) for j in range(g)])), 3)
out["position_cosine_vs_vertical_distance"] = dist_sim
del S, pn
# projector
m0 = get("mm.0.weight")            # (4096, 6144) out x in
print("mm.0", m0.shape, flush=True)
if m0.shape[1] != 6144:
    m0 = m0.T
blocks = [m0[:, k * 1536:(k + 1) * 1536] for k in range(4)]
cs = np.array([[float((blocks[a] * blocks[b]).sum() / (np.linalg.norm(blocks[a]) * np.linalg.norm(blocks[b]))) for b in range(4)] for a in range(4)])
out["mm0_cosine_between_2x2_positions"] = np.round(cs, 3).tolist()
mean_blk = sum(blocks) / 4
out["mm0_energy_shared_by_all_4_positions"] = round(float((mean_blk ** 2).sum() * 4 / sum((b ** 2).sum() for b in blocks)), 3)
for name, M in (("mm.0", m0), ("mm.2", None)):
    if M is None:
        M = get("mm.2.weight")
    sv = torch.linalg.svdvals(torch.from_numpy(np.ascontiguousarray(M))).numpy() ** 2
    out[f"{name}_shape"] = list(M.shape)
    out[f"{name}_rank_for_50_90_99pct"] = [int(np.searchsorted(np.cumsum(sv) / sv.sum(), q) + 1) for q in (0.5, 0.9, 0.99)]
    del M
json.dump(out, open("/home/trevor/Projects/Research/nonneural-visual/understand/glimmer_vision.json", "w"), indent=1)
print(json.dumps(out, indent=0))
