"""Cluster Qwen3.5-0.8B token embeddings into word classes. Saves one class id per token (no vectors)."""
import glob, sys, numpy as np, time
from safetensors import safe_open
K = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
snap = glob.glob("/home/trevor/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/*")[0]
f = glob.glob(snap + "/*.safetensors")[0]
with safe_open(f, "pt") as s:
    name = next(k for k in s.keys() if k.endswith("embed_tokens.weight"))
    E = s.get_tensor(name).float().numpy()
E = E - E.mean(0)
E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-6
# Train on tokens that actually occur in the training text, weighted toward frequent ones.
uni = np.fromfile("index/uni.u32", dtype=np.uint32).astype(np.float64)
seen = np.where(uni > 0)[0]
rng = np.random.default_rng(0)
C = E[rng.choice(seen, K, replace=False, p=uni[seen] / uni[seen].sum())].copy()
t0 = time.time()
for it in range(15):
    assign = np.empty(len(seen), dtype=np.int64)
    for s0 in range(0, len(seen), 16384):
        assign[s0:s0 + 16384] = np.argmax(E[seen[s0:s0 + 16384]] @ C.T, 1)
    for k in range(K):
        m = assign == k
        if m.any():
            v = E[seen[m]].mean(0)
            C[k] = v / (np.linalg.norm(v) + 1e-6)
    print(it, round(time.time() - t0), flush=True)
cls = np.empty(len(E), dtype=np.uint16)
for s0 in range(0, len(E), 16384):
    cls[s0:s0 + 16384] = np.argmax(E[s0:s0 + 16384] @ C.T, 1)
cls.tofile(f"index/class{K}.u16")
print("sizes", np.bincount(cls[seen], minlength=K)[:20])
